# Brilliance support on Windows

This guide covers Brilliance 2026.12.25 with Radiance 2.13.0. For earlier
versions, use the guides in your ZIP.
Start with [PREVIEW](PREVIEW.md) for installation, [At a glance](#at-a-glance)
for profiles and [Known issues](#known-issues) for hardware and model limits.

**The test machine.** Every figure here was measured on it unless a row says otherwise:

| Part | Setting |
|---|---|
| Cards | Four AMD Radeon AI PRO R9700 (gfx1201, 32 GB each) at 225 W (−25%), −25 mV, 3,200 MHz core ceiling (−400 MHz) and 2518 MHz VRAM for the 5,000-token results. Older measurements used 240 W and −20 mV or −50 mV |
| RAM | 128 GB (about 125.5 GiB usable) |
| System | Windows 11, AMD Adrenalin 26.11.2 (driver 32.0.32029.2010) |

Speeds are for one request at a time unless a row says otherwise. Other machines, cards or settings
give other figures.

In the Windows ZIP, start with `README.txt` or double-click `Brilliance Desktop.exe`. The bundled guides are in `docs/`.

## Radiance v2.13.0 on Windows

- **Custom plugins.** Rebuild against Brilliance SDK ABI 2 and Radiance ABI 53.
  Keep the executable and plugin DLLs together. The included KTQ build is
  `ktq-2.13.0-r0.7.8`. See [Plugins](#plugins) for supported combinations.
- **Memory.** The default `server.process-per-card: auto` chooses how many
  processes to use. When Windows limits how much a single process can pin,
  separate processes can keep more experts in RAM. They also need extra host
  memory. Run `.\serve.ps1 <profile> -Advise` with your usual `-Bus` selection
  to [compare plans](#one-process-a-card-process-per-card) without loading weights.
  For an uneven expert split across cards of different sizes, `per-card-budget: on`
  lets each card use its own capacity. The default is off.
- **Browser clients.** Since Radiance 2.12.1, a page allowed by `cors-origin`
  still needs an API key to open a WebSocket on `/v1/realtime` or
  `/v1/audio/speech/stream`. Allowing an origin does not enable a model or
  endpoint that the Windows build cannot serve.
- **Custom profiles from older versions.** Review the
  [2.12.0 settings changes](#radiance-v2120-on-windows) when upgrading from 2.11.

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
and the GPU still encodes the input. The recommended Nano and Hy4 EXL3 profiles
use this setting. A copy of the Nano profile can use `vram` instead. Setting
`mm-max-patches: 0` disables vision. Keep the profile's own patch budget to
enable it. See [Upstream features](#upstream-features) for decoder and format limits.

## Access and upgrade notes

These changes take effect in Brilliance 2026.12.22. Existing installations keep
their previous behavior until updated.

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
| Fleet and probes | Fleet includes virtual-pool spill, load phases and host-read metrics. A load whose caller disconnects or times out is dropped or stopped at a safe point unless another request, pin or hold still needs the model; an explicit unload cancels a load in progress; a prefetch (`load?wait=0`) does not displace busy models; earlier waits get host memory first; and a load that can never fit the host budget is refused before anything is unloaded ([MULTIMODEL.md](https://github.com/adamczhang/Brilliance/blob/main/docs/MULTIMODEL.md)). POST `/ping` still accepts JSON, form and query selection. An unauthenticated probe receives redacted status. Ctrl-Break keeps the configured `scheduler.drain-timeout` before the server closes. |
| Plugin ABI | Brilliance SDK ABI 2 on Radiance ABI 52. 2.12.0 keeps both numbers and extends the interface's layout, so a DLL built for 2.11.0 is refused by its layout fingerprint. Rebuild out-of-tree plugins with the matching Windows SDK. [Plugins](#plugins) |
| KTQ and int8 | Bailing and Qwen4 KTQ can use stock int8 and KTQ records in the same container. The separate float32 residual extension is outside the Windows package. |
| GPU kernels | The RDNA4 library includes fused int8 gate and quantization paths and paired BF16 QSA decoding. The runtime selects these by operator geometry. Private Qwen4 and ERNIE kernels remain separate. |
| Encoders and classifiers | The ModernBERT plugin supplies embeddings and classification. Use a container declaring the appropriate task. There is no recommended downloadable Windows profile for it. |
| Media | Native Windows uses the AMD or Media Foundation H.264 encoder. The image and video restoration code, including AAC passthrough, is built with FFmpeg. Specific restoration models have no Windows profile qualification yet. |
| Speech synthesis | The Windows server still refuses speech synthesis requests. Ming-3.0-TTS and the voice-clone API have no supported Windows profile. ONNX weight reading for conversion uses the native Windows file mapping layer. |
| PDF and device backends | UTF-8 document parts remain available. The PDF helper, Linux AQL chaining and the dedicated XP staging stream are unavailable in the Windows native HIP backend. The shipped GPU code targets both gfx1201 and gfx1200. |
| CPU tail | The CPU supports ISA auto-selection between AVX-512 VNNI, AVX-VNNI and plain AVX2. Windows uses WaitOnAddress and native thread affinity. The Intel core-type split that reads Linux sysfs is Linux-only. |

## Plugins

**Radiance Looper (Preview, RDNA4)** uses its own plugin folder. Select a preset in **Models → All**.
The Flash-Next presets `flashnext-2card-looper` and `flashnext-4card-looper` use two passes.
For Qwen4 with DFlash2, `qwen4-35b-1card-df2-hc-cascade` adds an expert hop during reasoning.
Review the adapter and matching JSON file in the download list. Switch to a standard preset to
disable Looper.

### Load a local container with or without a preset

In **Models → Local files**, select a file and choose **Native** for a one-GPU start, or choose a preset for its card layout, context, drafting and companion files. Native starts with one sequence, 8,192 tokens and drafting off. It uses the standard memory limits and placement planner. Use a preset for multi-card layouts or a model that needs a separate template or drafter.

```powershell
.\serve.ps1 -Model "C:\Models\example.rad" -Bus 3
.\serve.ps1 -Model "C:\Models\example.rad" -Bus 3 -Plugin off
.\serve.ps1 qwen4-35b-1card-df2 -Model "C:\Models\variant.rad" -Bus 3 -Plugin auto
```

**Model patch** in Desktop and `-Plugin` in PowerShell override the selection for one start. A profile can set `# brilliance-plugin: auto`, `off` or a specific installed ID. Without a directive, a profile’s explicit `server.kernels` list takes precedence over automatic selection. A single matching patch is selected automatically. If several match, choose an ID or **Off**. Off keeps the standard engine and support libraries. A model that requires a particular kernel can fail to load with that kernel disabled.

Brilliance reads the container’s architecture, quantization, model metadata and encoding records. Renaming a file does not select a different patch. A match is a candidate. The engine checks the actual architecture claims, SDK and tensor support at load time. Each server process has one plugin set. Switching patches restarts the server.

For a custom patch, see [Register a developer patch](#register-a-developer-patch).

### Profile defaults

Qwen4 one-card adaptive DFlash2, capped 16 GB and MTP presets use automatic detection.
The two-card IQ4R and IQ8R DFlash2 presets and fixed-window controls keep standard kernels
unless you select a patch. The Q4P comparison preset explicitly selects RadianceQwen4.
On the same IQ4R container the patch reduced single-stream throughput on two cards in
both test orders. The capped one-card run improved with two streams. Greedy output can change.

Keep KTQ enabled for KTQ and EXL3 files, GLM for GLM-5.3-Flash and RadianceErnie55
for ERNIE-5.5. ERNIE can appear ready and then reject generation without its attention
kernel. Hy4 traversal verification also needs SpecHub. Off leaves support libraries such
as SpecHub available. PP2×TP2 remains an explicit pipeline launch.

### Bundled plugins

The plugins a profile needs ship in the package and load with no extra steps: unzip the whole ZIP and start the profile, from the Desktop app or `serve.ps1`.

| Plugin | Profiles | Where it is |
|---|---|---|
| Relic-Y2K-20B-Chat (`relicy2k`) | `relic-y2k-20b-iq8r-v4-1card`, IQ8R-V4 | `share\radiance`, RDNA4 |
| radiance-mesh (`mistrallarge5`, `libr4d_mesh`) | Nano IQ2R-XL DFlash2 and pruned Flash IQ3R-S or GPTQ | `share\radiance-mesh` plus stock kernels, RDNA4 |
| NemoChonk Nano (`mistrallarge5`, `nano_r4d`) | `nemochonk-nano-2card`, IQ8R trunk and MXFP4 experts with MTP | `share\radiance`, RDNA4 |
| Dyluhn’s additions to radiance-ktq, `hyv4flash_ktq`, `libr4d_hy4flash` and the packed table reader in `ktqi` | Hy4.1 Flash KTQ M350 | Same plugin home as radiance-ktq |
| radiance-ktq (`ktq-2.13.0-r0.7.8`): `ktqi` kernels, `qwen4_ktq`, `bailing_ktq` with `libr4d_bailing`, `nemochonk_ktq` with `libr4d_nemochonk` and Next's `libr4d_heph`, `museglimmer_ktq` with `libr4d_museglimmer` | Hy4-flash EXL3 (`hy4-2card-m300`, `hy4-2card-m300-batch2048`, `hy4-4card-m410`), Ling 3.0 Flash Sante EXL3, Muse Glimmer 1.5 30B KTQ, NemoChonk Nano KTQ and Qwen4-35B KTQ | `share\radiance`, the package's own plugin home |
| `libr4d_ernie55` (RadianceErnie55) | every `ernie55-*` profile | `share\radiance-ernie55`, first when selected for ERNIE-5.5 |
| `opencast` (RadianceOpenCast) | Custom GPU profiles only. Requires a matching `.ocast` bundle and its GGUF/JSON shim. Neither ships. See `docs/REFERENCE.md` in the package, "RadianceOpenCast". | `share\radiance-opencast`, added by `serve.ps1` when `kernels:` names `opencast` |
| `libr4d_qwen4` (RadianceQwen4) | `qwen4-35b-2card-df2-fixed-q4p` selects it for comparison with `qwen4-35b-2card-df2-fixed-ctl`. Its greedy output can differ from the standard kernels. | `share\radiance-qwen4`, first when selected for a compatible Qwen4 model |
| `glm`, `spechub` | GLM-5.3-Flash; the profiles whose `kernels:` list names `spechub` | `share\radiance` |
| PP2xTP2 | `*-pp2tp2` | not a plugin: started with `tools\serve-pipe.ps1`, not from the Desktop app |

- **If a plugin is missing,** the start stops and names it, and the Desktop app says which plugin is missing. Extract the whole ZIP again into a new folder: security software can remove a plugin file.
- **A plugin must match this Brilliance.** Use the bundled Windows DLLs for your card (gfx1201 or gfx1200), not Linux `.so` files. Before reading metadata, Brilliance checks Radiance ABI 53, the Brilliance SDK ABI 2 descriptor and the layout fingerprint. A refusal identifies the DLL. Rebuild it against the matching Windows SDK or remove it from the search path.
- **`RADIANCE_HOME`** replaces the package's own plugin home. If you set it for another Radiance, clear it: `serve.ps1` warns when it points outside the package, and the Desktop app ignores it.
- **What loaded:** with `server.log: debug` in the profile, the log has one line per plugin (name, version, path, kernels). At the normal level it says which plugins were shadowed, which declined this machine and which the `kernels:` list left out.

The KTQ kernels and architectures include upstream changes since `ktq-2.9.0-r0.6.10`; existing profiles
need no edits. The experimental PP2×TP2 pipeline retains
the first-stage calibration fix from the Radiance 2.9.0 fork. In Local Models, select a pipeline profile and use **Copy command**.

### Register a developer patch

Install only trusted Windows DLLs built for the current Brilliance SDK and GPU target. A patch is native code with the same access as the server. The launcher looks for a descriptor inside each separately installed `share/radiance-<id>` home. It never imports code from a model folder. For example, place `brilliance-plugin.json` and `kernels/example_fast.dll` inside a folder you create named `radiance-example` under the package’s share directory.

```json
{"id":"example","label":"Example developer / Qwen4","arch":"qwen4exp","quant":"","model_type":"qwen4_moe","n_layers":40,"n_embd":2048,"kernel":"example_fast"}
```

Use lowercase IDs beginning with a letter and up to 48 letters, digits, underscores or hyphens. The home suffix must equal the ID. Match `arch` and `quant` exactly. Optional `model_type`, `n_layers` and `n_embd` narrow that match. Supply a `kernel` DLL stem, an `architecture` DLL stem, or both. An architecture replacement goes under `architectures` with the same DLL stem as the implementation it shadows. Two different stems claiming the same architecture and quantization are rejected by the engine. Keep each patch in its own home with only the DLLs it requires.

The Windows launcher and Desktop resolve these descriptors. The underlying `radiance.exe` reads a configuration and the resolved plugin homes. A direct engine invocation must provide the configuration and plugin search order itself. CPU, service and multi-model launches retain their existing configuration paths.

## At a glance

The portable desktop app requires Windows 11 x64 with its built-in WebView2 runtime.
Extract the complete ZIP to a writable folder and open `Brilliance Desktop.exe` for local model
management, monitoring, the Sandbox and BetterBench. New chats start in **Chat**; switch to **Agent**
while idle for tools. [Desktop setup and recovery](DASHBOARD.md)

For the production API, run `"Brilliance Server.cmd" <profile>` in Command Prompt or
`& ".\Brilliance Server.cmd" <profile>` in PowerShell. Use `serve.ps1` for PowerShell scripts,
setup and updates. [API quick start](PREVIEW.md)

One row for each model: its status, profiles, host memory, main limits and speed. The sections
below hold the detail and the evidence. See the recommendations below for each card count.

**The status words**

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

**One process, or one process a card.** A profile runs one process for all its cards unless it says
"one process a card". With one process a card, each card's process pins its own share of host
memory, which makes the big four-card models faster. They take pictures, video and audio, and draft, as
one process does ([One process a card](#one-process-a-card-process-per-card)).

Some four-card measurements used source-only variants that reserve extra VRAM on the test machine.
See [speed card measurements](#speed-card-measurements) for test settings and additional
concurrency levels. The first number is one request. These older measurements reflect the profiles at the time.
For current single-request figures, see [Recommended quant](#recommended-quant-one-per-model-family).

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
| NemoChonk Nano IQ2R-XL (34.34 GiB) | **Preview** | `nemochonk-nano-iq2r-xl-df2-1card` (1), `nemochonk-nano-iq2r-xl-df2-2card` (2) | 4.61 GiB pinned | Text, tools and pictures. DFlash2, one 32K session, Pixtral in RAM | See Recommended below |
| NemoChonk Flash pruned IQ3R-S (160.46 GiB) | **Preview** | `nemochonk-flash-pruned-4card` (4) | 52 GiB host pool. Allow 100 GiB available | Text, tools and pictures. MTP, one 32K session, Pixtral in RAM | See Recommended below |
| NemoChonk Flash pruned GPTQ (165.72 GiB) | **Preview** | `nemochonk-flash-pruned-iq3r-gptq-4card` (4) | 54 GiB host pool. Allow 102 GiB available | Text, tools and pictures. MTP, one 32K session, Pixtral in RAM | See README |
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
| DeepSeek-V4.1-Flash-1214, IQR-V4 u2fast (251.94 GiB) | **Runs** with one process per card | `deepseek41-4card-wave4` (4), `deepseek41-4card-heat36` (4), `deepseek41-4card-pool36` (4), `deepseek41-2card` (2), `deepseek41-2card-oneproc` (2) | TP4 DSpark 52 GiB pinned pool, TP4 BF16 42 GiB pinned, TP2 40 + 24 GiB, plus startup overhead | Requires `deepseek41-1214-minja.jinja`. One 32K session. Recommended profiles accept still images | At 5K, BF16 49.16 without the recording or 48.55 with it, Wave 4 40.20 · TP2 5.2 on the earlier speed card |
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
| Community conversions ([four checked once](#community-containers-tested-on-windows)) | No status word | No profile | - | Uncensored or abliterated by their authors | - |
| Other upstream models | **Not run** | No profile | - | No other model or modality has run on Windows | - |

The Sandbox fleet (`sandbox`, one entry for each one-process profile) is a **Preview**: switching
to LTX on one card once gave a VRAM-admission 503 ([known issues](#known-issues)).

**What fits on which machine.** A big model's experts that do not fit the cards sit in pinned host
memory, ordinary RAM or the drive, fastest first. Windows limits what one process may pin:

| RAM | 1 card | 2 cards | 4 cards | 4 cards, one process a card |
|---|---|---|---|---|
| 128 GB | about 98 GiB | 48 GiB | 23 GiB | 106 GiB in all |
| 96 GB | about 75 GiB | 36 GiB | 17 GiB | 76 GiB in all |
| 64 GB | about 46 GiB | 22 GiB | 10 GiB | 44 GiB in all |

Compare the pinned figures above with these, and keep at least 6 GiB of RAM free beside the server.
`.\serve.ps1 <profile> -Check` prints your machine's limits, and `.\serve.ps1 <profile> -Advise`
plans a profile both ways without loading a weight. `MEMORY.md` has the full sizing guide.

### Recommended quant (one per model family)

Each rate is **decode tokens per second for one request after 5,000 input tokens**.
The server counted the prompt after templating, with zero cached input tokens.
Each profile generated 256 tokens at temperature zero, including reasoning.
Some models spent the entire budget on reasoning. Separate prompts checked the
answers and media inputs. These are individual measurements, so small differences
may vary between runs. Prompt processing time is excluded.

The Windows source build used Radiance 2.13.0 on 32 GiB Radeon AI PRO R9700s
at 225 W (−25% board power), −25 mV, −400 MHz core offset and 2518 MHz VRAM.
Hy4.1 Flash, Nano M382 and DeepSeek 1214 V2 used 255 W (−15% board power), −50 mV, −400 MHz core offset and 2700 MHz VRAM.
Four-card runs reserved extra VRAM on the fourth card. The 16 GB profile ran
on an R9700 with a 14 GiB limit. **Avoid this Qwen4 profile on RX 9070 XT**
while [the startup crash](https://github.com/adamczhang/Brilliance/issues/39) remains unresolved.

For each model and card count we recommend the fastest measured profile that passed
the native input checks. The README lists other files, contexts and prefill batches.
The [speed card](#speed-card-measurements) below describes earlier short prompts
and concurrent throughput. Those results still appear in the At a glance table.

| Family | Profile (cards) | Container | Decode, tok/s | Notes |
|---|---|---|---|---|
| ERNIE-5.5-Flash-Preview | `ernie55-4card-iq3rs-ppc-dspark` (4), `ernie55-2card-iqr` (2, preview); its own server, not in the Sandbox | 4 cards: [gostar77's IQ3R-S](https://huggingface.co/gostar77/ernie-5.5-flash-iq8r-dspark-radiance), `ernie55-iq3rs-iq8r-h8-dspark-experimental.rad`; 2 cards: [eniga's IQR-V4](https://huggingface.co/eniga/ernie-5.5-flash-iqr-v4) | 2 cards — 12.38 · 4 cards — 92.21 | The MXFP4 container (`ernie55-4card-ppc`, `ernie55-4card`): higher fidelity, about 27-29. IQ3R-S's greedy text matched MXFP4 on 4 of 20 prompts; every checkable answer was correct on both |
| DeepSeek-V4.1-Flash-1214 | `deepseek41-2card` (2), `deepseek41-4card-pearcenator-v2` (4) | 2 cards — [IQR-V4 u2fast](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD), 4 cards — [V2 with DSpark](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-IQR-V4-1.83bpw-RAD/tree/50f2f4ff3e0e54f6613e276d434c31243bd34371) | 2 cards — 5.06 · 4 cards — 57.95 | Use the template from the same revision as each model. V2 needs 78 GiB available RAM. Wave 4 uses the original file. |
| Hy4.1 Flash | `hy41-ktq-2card` (2), `hy41-iqr-4card` (4) | 2 cards — [Dyluhn's KTQ M350](https://huggingface.co/Dyluhn/Hy4.1-flash-KTQ-3.5bpw-radiance), 4 cards — [Pearcenator's IQR-V4 4.66 bpw V2](https://huggingface.co/Pearcenator/Hy4.1-flash-IQR-V4-4.66bpw-RAD/tree/3a006e789ba65bf03668cd455ec4e477ed02da71) | 2 cards — 87.04 · 4 cards — 144.85 | [DFly2.1, pictures and video](#hy41-flash-iqr-v4). |
| Hy4-flash | `hy4-4card-m410` (4), `hy4-2card-m300-batch2048` (2) | [keptn's EXL3](https://huggingface.co/keptn/hy4-flash-exl3): `hy4-flash-exl3-v3-m410.rad` (4 cards), `hy4-flash-exl3-v3-m300.rad` (2 cards) | 2 cards — 117.96 · 4 cards — 143.52 | The two-card choice uses 2,048-token prefill batches. Both choices support images and video. |
| Qwen3.8-Flash-Next | `flashnext-4card` (4), `flashnext-2card` (2) | [IQR-V4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4) | 2 cards — 171.60 · 4 cards — 216.65 | Swift-1.5 `-tier-l` and `-tier-s`: not run, no profile |
| Qwen4-35B-A3B | `qwen4-35b-1card-df2` (1), `qwen4-35b-iq8r-df2-2card` (2) | 1 card — [davetha's IQ4R-V4 + DFlash2](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2), 2 cards — [IQ8R + DFlash2](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn) | 1 card — 218.81 · 2 cards — 269.25 | For two cards the smaller IQ4R also supports a fixed draft window. Its adaptive profile preloads the lookup table when RAM allows. |
| Qwen4-35B-A3B, 16 GB cards | `qwen4-35b-1card-16g` (1) | davetha's IQ4R-V4 + DFlash2 | 1 card — 128.39 | R9700 limited to 14 GiB. Avoid this profile on RX 9070 XT while [#39](https://github.com/adamczhang/Brilliance/issues/39) remains unresolved. |
| Qwen3.8-27B | `qwen27-preview` (1), `qwen27-iq8r-2card` (2) | [IQ4R-L-V4](https://huggingface.co/StillDeadcode/qwen3.8-27b-iqr-v4) on one card, IQ8R-V4 on two | 1 card — 76.94 · 2 cards — 103.93 | The two-card file uses IQ8R for higher precision. |
| Inkling 2 Mini | `inkling2-mini-iqr-v4-1card` | [StillDeadcode's IQ4R-V4 + DFlash2](https://huggingface.co/StillDeadcode/inkling-2-mini-iq4r-v4) | 1 card — 118.57 | Radiance 2.3 and later refuse the older IQ8R and DSpark files |
| Nemotron 3.5 Bolt E4B | `nemotron-bolt-e4b-i8g-1card` | [keptn's I8G + DFlash](https://huggingface.co/keptn/nemotron-3.5-bolt-e4b-i8g) | 1 card — 170.40 | A4 is 1.33 GiB smaller and faster at one stream in the screen. I8G is closer to BF16 and has higher total throughput at four streams |
| Nemotron 3.5 Bolt 74B-A9B | `nemotron-bolt-74b-2card` | [keptn's W4A8 + LiLiCorr](https://huggingface.co/keptn/nemotron-3.5-bolt-74b-a9b-w4a8) | 2 cards — 145.86 | The 65,536-token layout backed three full sessions and reached 232.4 tok/s total in the screen |
| Nemotron Cascade 3 30B | `nemotron-cascade-3-30b-iq6r-1card` | [kr4ckhe4d's IQ6R](https://huggingface.co/kr4ckhe4d/Nemotron-Labs-Cascade-3-30B-A3B-Radiance-IQ6R) | 1 card — 131.05 | IQ4R-V4 (`nemotron-cascade-3-30b-iq4r-1card`) is 5.71 GiB smaller and peaks at 21.74 GiB of VRAM instead of 30.52 GiB, and was slower on the speed card: 109.1 tok/s, 305.0 total at four streams. The file was calibrated on chats from HuggingFaceH4/no_robots (CC-BY-NC-4.0), as [its model card](https://huggingface.co/kr4ckhe4d/Nemotron-Labs-Cascade-3-30B-A3B-Radiance-IQ6R) says |
| Ornith 1.5 9B | `ornith-1.5-9b-1card` | [keptn's IQ8R](https://huggingface.co/keptn/ornith-1.5-9b-iq8r) | 1 card — 117.01 | 256K context loaded with four slots |
| Ornith 1.5 35B-A3B | `ornith-1.5-35b-1card` | [keptn's W4A8](https://huggingface.co/keptn/ornith-1.5-35b-a3b-w4a8) | 1 card — 166.76 | 192K context loaded with four slots |
| Ornith 1.5 122B | `ornith-1.5-122b-4card` | [keptn's W4A8 + DFlash2](https://huggingface.co/keptn/ornith-1.5-122b-w4a8-dflash2) | 4 cards — 162.92 | 224K context and eight slots. |
| Relic-Y2K-20B-Chat (ChatY2K) | `relic-y2k-20b-iq8r-v4-1card` (1) | [IQ8R-V4](https://huggingface.co/dad-vibes/ChatY2K-IQ8R-V4-Radiance/tree/bfd2e2d36329f412dee3700325c81f053902ef8d) | 1 card — 28.78 | See the profile settings below. |
| NemoChonk Nano 95B-A7B | `nemochonk-nano-iq2r-xl-df2-1card` (1), `nemochonk-nano-ktq-next-m382-2card` (2) | [IQ2R-XL + DFlash2](https://huggingface.co/danielcherubini/NemoChonk-Nano-95B-A7B-Preview-Radiance/tree/11bc838b60d36f8c5e60165e7e9f05cba9570017) (1), [KTQ V1-Next M382 + MTP](https://huggingface.co/ktquant/nemochonk-nano-95B-a7b-preview-ktq/tree/9974d467bb246b76f7f2783e1abf1f70a88e7268/v1-next) | 1 card — 110.94, 2 cards — 219.71 | M382 uses HEPH, WHT6 transfers and Pixtral in RAM. IQ8R with two drafts remains available. |
| NemoChonk Flash 422B | `nemochonk-flash-pruned-4card` (4) | [Pruned IQ3R-S](https://huggingface.co/gostar77/NemoChonk-Flash-422B-IQ3R-Pruned-RAD/tree/a9a26d7b790a1c94ff9f315a5e392419c22c1d29) | 4 cards — 69.70 | Allow 100 GiB available RAM. The profile splits experts by width and uses the bundled routing recording. Pixtral runs from RAM. |
| Ling 3.0 Flash Sante | `ling-sante-exl3-m300-2card` (2), `ling-sante-w4a8-4card` (4) | 2 cards: [EXL3-V3 m300](https://huggingface.co/keptn/ling-3.0-flash-sante-exl3). 4 cards: [W4A8](https://huggingface.co/keptn/ling-3.0-flash-sante-w4a8) | 2 cards — 175.08 · 4 cards — 166.21 | EXL3 backs four 96K sessions. W4A8 on two cards backs one 64K session. |
| Muse Glimmer 30B | `muse-glimmer-30b-2card` | [StillDeadcode/muse-glimmer-30b-iq8r-dflash](https://huggingface.co/StillDeadcode/muse-glimmer-30b-iq8r-dflash) | 2 cards — 67.84 | See the profile settings below. |
| Muse Glimmer 1.5 30B | `muse-glimmer-1.5-30b-ktq-1card-m595` (1), `muse-glimmer-1.5-30b-ktq-2card-m595` (2) | [KTQuant v2.2 M595](https://huggingface.co/ktquant/muse-glimmer-1.5-30b-ktq): `muse-glimmer-1.5-30b-ktq-v1-m595-dflash2.rad` | 1 card — 71.92 · 2 cards — 118.64 | One file for both layouts. Vision uses system RAM on one card. |
| Qwen3.6-35B-A3B | `qwen36-35b-2card` | [StillDeadcode/qwen3.6-35b-a3b-iq8r](https://huggingface.co/StillDeadcode/qwen3.6-35b-a3b-iq8r) | 2 cards — 234.35 | See the profile settings below. |
| GLM-5.3-Flash | `glm53-flash-4card-ppc-decode-mtp` (4) | [IQR-V4 with native MTP](https://huggingface.co/AustinM731/glm-5.3-flash-iqr-v4-mtp) | 4 cards — 41.72 | 64K context, one request, pictures with the vision tower in RAM. |
| GPT-OSS 120B | `gpt-oss-120b-iq4r-v4-4card` (4) | [IQ4R-V4](https://huggingface.co/AustinM731/gpt-oss-120b-iq4r-v4) | 4 cards — 121.60 | 32K context, reasoning and Harmony tools. |

[Mistral Medium 3.5 128B Q4_K_M](#mistral-medium-35-128b-q4_k_m) remains in Preview.
Its weights were unavailable for this comparison.

### Speed card measurements

The December 20 single-request measurements cover 28 one- and two-card profiles on
Radiance 2.11.0. Three greedy story prompts generate 256 tokens each, including reasoning.
The rate combines the decode tokens and elapsed decode time across all three prompts.
The R9700s ran at 240 W (-20% board power), -20 mV and 2518 MHz VRAM.

Four-card figures and concurrent totals come from the December 18 speed card on
Radiance 2.10.1, except for Muse Glimmer 1.5 KTQ and Cascade 3 totals measured on
Radiance 2.11.0 on December 19 and 20 respectively. Totals show the best measured
throughput within the shipped limits, up to eight streams, at the same tuning.
Four-card tests reserve extra VRAM on the fourth card.
The Qwen4 16 GB row uses a capped R9700. Speed on physical 16 GB cards is unverified.
The Mistral result uses a local fused Q4_K_M conversion with the published EAGLE head.
The ChatY2K test file has the published weights with different conversion metadata.

The local Mistral file is `mistral-medium-3.5-q4km.rad`. Its fused layout differs from the
published Q4_K_M file. Treat its speed as a reference for the local conversion. The EAGLE
file matches the published SHA-256.

On Radiance 2.13, two-card Flash-Next reached 193.6 tok/s for one request with
adaptive drafting and 182.7 with the depth-two cap. At eight requests the difference
fell within run-to-run variation. The default now uses adaptive drafting without the
cap. The `-depth3` name remains available with the same settings. Draft length can
change greedy output.

The tables report the full pass on build `fd2a93c6a77f`. Repeats are separate.
Hy4 M300 batch 2048 reached 88.8, 114.6 and 125.4 tok/s with two streams across
three starts. Hy4 M410 reached 217.4, 168.3 and 206.7 tok/s with four streams.
Draft acceptance and request timing varied. These results depend on workload and cache state.

These earlier runs used extra request slots. The December 18 speed card and Setup exclude these totals.

| Profile | Settings changed for this test | Streams | Total tok/s |
|---|---|---:|---:|
| `mistral-medium-35-4card` | max-num-seqs 4 | 4 | 42.1 |
| `ernie55-4card-iq3rs-ppc-dspark` | max-num-seqs 4 | 2 | 104.5 |
| `ernie55-4card-iq3rs-ppc-dspark` | max-num-seqs 4 | 4 | 149.9 |
| `glm53-flash-4card-ppc-decode-mtp` | max-num-seqs 4, max-model-len 16384 | 2 | 55.0 |
| `glm53-flash-4card-ppc-decode-mtp` | max-num-seqs 4, max-model-len 16384 | 4 | 68.3 |
| `deepseek41-2card` | max-num-seqs 4 | 2 | 6.5 |
| `deepseek41-2card` | max-num-seqs 4 | 4 | 8.3 |
| `hy4-2card-m300` | max-num-seqs 4 | 4 | 158.0 |
| `flashnext-4card` | max-num-seqs 16 | 16 | 863.5 |
| `flashnext-2card` | max-num-seqs 16 | 16 | 794.4 |
| `qwen4-35b-1card-df2` | max-num-seqs 32 | 8 | 730.3 |
| `qwen4-35b-1card-df2` | max-num-seqs 32 | 16 | 1,072.2 |
| `qwen4-35b-1card-df2` | max-num-seqs 32 | 32 | 1,399.6 |
| `qwen27-preview` | max-num-seqs 8 | 8 | 306.9 |
| `inkling2-mini-iqr-v4-1card` | max-num-seqs 8 | 8 | 520.4 |

### One- and two-card prompt lengths

Each row gives the short-request decode rate, then time to first token (TTFT) and
decode speed for a 1,000-token and a 10,000-token prompt. The longer requests use
different field journals, include the chat template in the count and generate 128
greedy tokens. No input tokens came from the prefix cache. The prompt content changes
with length, so draft acceptance can also change. Compare the same column across builds.

| Profile | Short tok/s | 1K TTFT (ms) | 1K tok/s | 10K TTFT (ms) | 10K tok/s |
|---|---:|---:|---:|---:|---:|
| `inkling2-mini-iqr-v4-1card` | 147.8 | 160.3 | 144.0 | 1620.4 | 147.0 |
| `muse-glimmer-1.5-30b-ktq-1card` | 86.9 | 622.5 | 314.2 | 6226.2 | 170.9 |
| `nemotron-bolt-e4b-i8g-1card` | 159.7 | 73.8 | 161.0 | 832.9 | 145.5 |
| `nemotron-cascade-3-30b-iq6r-1card` | 135.0 | 112.3 | 134.5 | 1013.9 | 132.1 |
| `ornith-1.5-35b-1card` | 165.2 | 85.8 | 173.6 | 739.0 | 155.4 |
| `ornith-1.5-9b-1card` | 95.4 | 90.8 | 114.5 | 1000.7 | 124.3 |
| `qwen27-preview` | 66.8 | 350.0 | 105.0 | 3617.6 | 104.9 |
| `qwen4-35b-1card-16g` | 182.1 | 342.4 | 220.0 | 1496.7 | 180.1 |
| `qwen4-35b-1card-df2` | 192.1 | 134.2 | 247.5 | 921.6 | 214.2 |
| `qwen4-35b-1card-mtp` | 203.7 | 137.2 | 219.3 | 945.6 | 239.7 |
| `relic-y2k-20b-iq8r-v4-1card` | 29.6 | 296.4 | 29.5 | 3390.3 | 29.0 |
| `deepseek41-2card` | 5.2 | 6351.9 | 5.3 | 53635.7 | 5.2 |
| `ernie55-2card-iqr` | 14.5 | 2500.5 | 15.7 | 11746.1 | 17.9 |
| `ernie55-u21-2card` | 10.9 | 2414.5 | 10.8 | 14003.4 | 10.5 |
| `flashnext-2card` | 168.8 | 294.6 | 176.2 | 1780.8 | 154.5 |
| `flashnext-2card-512k` | 177.5 | 304.1 | 156.5 | 1770.8 | 216.0 |
| `hy4-2card-m300` | 74.5 | 333.2 | 114.7 | 2978.7 | 109.9 |
| `hy4-2card-m300-batch2048` | 82.2 | 388.7 | 113.3 | 3165.3 | 110.3 |
| `ling-sante-exl3-m300-2card` | 186.7 | 197.0 | 181.2 | 1747.6 | 130.0 |
| `ling-sante-w4a8-2card` | 117.2 | 238.1 | 107.0 | 1942.2 | 87.5 |
| `muse-glimmer-1.5-30b-ktq-2card` | 86.8 | 491.9 | 414.0 | 4454.4 | 152.5 |
| `muse-glimmer-30b-2card` | 112.1 | 276.8 | 165.7 | 2985.8 | 126.5 |
| `nemochonk-nano-2card` | 140.8 | 157.0 | 126.3 | 1619.7 | 141.2 |
| `nemotron-bolt-74b-2card` | 137.3 | 206.8 | 147.2 | 1992.2 | 147.0 |
| `qwen27-iq8r-2card` | 85.4 | 264.7 | 135.5 | 2340.1 | 133.0 |
| `qwen36-35b-2card` | 209.8 | 107.1 | 246.8 | 736.7 | 250.7 |
| `qwen4-35b-2card-df2` | 261.3 | 110.3 | 350.5 | 775.9 | 326.9 |
| `qwen4-35b-iq8r-df2-2card` | 233.8 | 125.7 | 276.1 | 821.8 | 277.0 |

Hy4 M300 batch2048 measured 67.2 tok/s on the first short set and 82.2 and 82.2
on two repeats. The table uses the median. DeepSeek completed all requests and
both processes exited cleanly. The monitoring script flagged a stop during cleanup.
A separate check confirmed unchanged tuning and no GPU fault or memory limit breach.

## Not supported and refused

| What | Why | Use instead |
|---|---|---|
| Speech synthesis and music models | The Windows build refuses `/v1/audio/speech` for every model (501) ([Upstream features](#upstream-features)) | Nothing in this build |
| 0.2.2's containers and profiles, 0.3.1's two Inkling 2 containers, mikoskinen's EXL3 DeepSeek-V4.1 container, a `.rad` of an older format version | **Refused** by name before loading: their weight formats or drafters are no longer served | The file in [Deprecated and unsupported models](#deprecated-and-unsupported-models) |
| A container whose weights are block FP8, MXFP4, M2XFP4 or ParoQuant | **Refused** at start, naming the first such weight: Radiance 2.x has no GEMM for them. Two exceptions are served: ERNIE-5.5's MXFP4 routed experts, which its plugin reads as stored, and MXFP4 in the DFlash2 drafters the published containers carry | The model's IQ8R or IQR-V4 `.rad`, or a conversion with `rad-convert` ([Find your model file](#find-your-model-file)) |
| GGUF files and other engines' formats | Not served: Radiance serves `.rad` containers and the checkpoint folders upstream serves at their own precision. `rad-convert` imports a GGUF whose architecture has a plugin that claims it (Mistral Medium 3.5's Q4_K_M and Q4_K_S) into a `.rad` | The model's `.rad` |
| Gemma 4 26B-A4B | No profile; 0.2.2's FP8 container is refused | `gemma4-31b-1card` or `gemma4-12b-1card` |
| ERNIE-5.5-Flash-Preview on 1 card, or the IQ8R/MXFP4 and IQ3R-S containers on 2 cards | **Not supported.** One process at two cards may pin about 47.8 GiB against about 80 GiB of pools, and is refused at plan. One process a card at two cards was admitted at plan only with about 11.4 GiB of experts a rank read from the drive; it has not been run and there is no profile. Two cards serve eniga's IQR-V4 container instead (`ernie55-2card-iqr`, Preview) | `ernie55-2card-iqr` on two cards; `ernie55-4card-ppc` or `ernie55-4card` on four |
| ERNIE-5.5-Flash-Preview on 3 cards | **Not supported:** no profile. It loads with upstream's split, but reads about 7.3 GiB of experts a rank from the drive and decoded at about 6-7 tok/s | The four-card profiles |
| GLM-5.3-Flash on 1 or 2 cards | **Not supported** on a 128 GB machine. Its routed experts cannot be read from the drive tier, so two cards would need about 106 GiB pinned, past the about 90 GiB that one process a card may pin there; one process is refused at its 47.8 GiB cap | `glm53-flash-4card-ppc` or `glm53-flash-4card` |
| ERNIE-5.5's bundled DSpark drafter | On in the IQ3R-S profiles: one process a card (`ernie55-4card-iq3rs-ppc-dspark`) 81.0 tok/s against 62.9 off, one process (`ernie55-4card-iq3rs-dspark`) 76.6 against 63.3. Drafting can change greedy wording: on 2026-12-13 `ernie55-4card-iq3rs-ppc-dspark` parted from `-Draft off` at the 10th token of a prose answer (a 0.22 nat near-tie), also with `BRILLIANCE_EXACT_VERIFY=1` (known issue 5). The identity checks of 2026-12-06 (Brilliance 0.4.1, before 0.4.6 brought RadianceErnie55's width split of the experts) covered other settings: IQ3R-S + DSpark in one process with shard-trunk and shard-attn pinned and the fixed window, 10 of 10 golden prompts identical to drafting off; and one process a card against one process, at the same drafting setting, 10 of 10. In the MXFP4 profiles: on in one process a card since 0.4.2 (`ernie55-4card-ppc`, measured with extra VRAM reserved: 48.9 tok/s against 41.4 off, greedy text and log-probabilities identical to one process on the golden prompts, 10 of 10; 2026-12-06, the same settings); off in one process, where it is identical (with shard-trunk and shard-attn pinned; measured with a variant removed in 0.4.1) but slower, 24.4 against 28.9, since its own experts take about 6.7 GiB of each card | `ernie55-4card-iq3rs-ppc-dspark` |
| Radeon RX 9060 series (`gfx1200`) | **Preview, in the same package:** every GPU module carries a `gfx1200` code object beside the `gfx1201` one, and the engine loads the card's own. Community-tested on an RX 9060 XT with MiniCPM5-2B. The released 0.4.5 package passed the validation kit there ([#20](https://github.com/adamczhang/Brilliance/issues/20): AMD driver 32.0.32029.2010, Windows 11 build 26300; `device_test`, the named self-test cases, `minicpm5-2b-1card` loading and answering, and a clean Ctrl-Break stop), and 2026.12.18-r2 passed it with `qwen4-35b-1card-16g` included ([#47](https://github.com/adamczhang/Brilliance/issues/47)). Not run by the maintainers, who have no `gfx1200` card. These cards have 16 GB or less: the README's "16 GB cards" table lists what fits; an 8 GB card runs MiniCPM5-2B only. `docs\VALIDATE-RDNA4.md` is a short functional check whose report can be filed as a GitHub issue | `minicpm5-2b-1card`; on 16 GB, `qwen4-35b-1card-16g` |
| Radeon RX 9070 series (`gfx1201`, 16 GB) | **Preview:** shares the `gfx1201` target with the R9700; not run by the maintainers on a 9070; community reports wanted. An RX 9070 XT passed the validation kit with the released 2026.12.20 package and `minicpm5-2b-1card` ([#51](https://github.com/adamczhang/Brilliance/issues/51)). `qwen4-35b-1card-16g` has a startup crash report with no verified fix on that card ([#39](https://github.com/adamczhang/Brilliance/issues/39)), so avoid it there. The same GPU code as the R9700 with half its memory: the README's "16 GB cards" table lists what fits, with `-16g` profiles that hold the card to 14 GiB. `docs\VALIDATE-RDNA4.md` is a short functional check whose report can be filed with the RX 9070 validation issue form | `minicpm5-2b-1card` |
| Radeon RX 7900 series (`gfx1100`) | Experimental single-card source build only. [Contributor testing](https://github.com/adamczhang/Brilliance/pull/32) covered Qwen4 DFlash2 text on an RX 7900 XT with an earlier build, and [the 2026.12.18-r2 source](https://github.com/adamczhang/Brilliance/pull/40#issuecomment-7860402983) passed the four RDNA3 device tests and a short one-card generation. Multi-card operation is unverified. | See “RX 7900 source build” in the repository README. |
| Other GPUs, Windows before 11 | **Not supported:** the package carries GPU code for `gfx1201` and `gfx1200` only and is checked on Windows 11 | Radeon AI PRO R9700; Radeon RX 9070 and RX 9060 cards as a **Preview** (above) |

## Models and card counts

Two-card Ling Sante uses two draft tokens by default on both EXL3 and W4A8.
The `-depth2` names keep working. Earlier throughput measurements used three
draft tokens. Shorter verification remains optional on these profiles.

- `hy4-2card-m300-verify3` changes only the draft length relative to `hy4-2card-m300`.
- `hy4-2card-m300-batch2048-verify3` changes only the draft length relative to `hy4-2card-m300-batch2048`.
- `ernie55-u21-2card-verify3` changes only the draft length relative to `ernie55-u21-2card`.

One block a model, with what was checked on each card count. A card count not listed has no
profile. Status words are explained in [At a glance](#at-a-glance).

### Profile files and requirements

| Model | Status and profile | Requirements |
|---|---|---|
| DeepSeek 1214 V2 | **Preview** Profiles: `deepseek41-4card-pearcenator-v2` | Four cards, V2 template and DSpark. |
| DeepSeek 1214 prefill and placement | **Preview** Profiles: `deepseek41-2card-pearcenator`, `deepseek41-2card-wave4`, `deepseek41-4card-pearcenator`, `deepseek41-4card-pool36` | Use the original u2fast file. |
| DeepSeek 1214 bakon3 | **Preview** Profiles: `deepseek41-4card-bakon3` | Uses the bakon3 file with an embedded template. |
| DeepSeek V4 Pro Qwen 9B | **Preview** Profiles: `ds-v4-pro-qwen35-9b-heretic-1card` | Contributor layout for an RX 7900 XT source build. |
| Flash-Next Coder | **Preview** Profiles: `flashnext-coder-gguf-1card` | One card with the GGUF plugin. |
| Two-stage pipelines | **Preview** Profiles: `flashnext-pp2tp2`, `qwen4-35b-pp2tp2` | Four cards. Start with `tools\serve-pipe.ps1`. |
| Hy4.1 Flash | **Preview** Profiles: `hy41-ktq-2card`, `hy41-ktq-4card`, `hy41-iqr-4card`, `hy41-4card` | [KTQ, IQR-V4 and INT4](#hy41-flash-iqr-v4) with DFly2.1, pictures and video. |
| Hy4 M300 legacy | **Preview** Profiles: `hy4-2card-m300-batch2048-legacy` | Text only. Use the current M300 profile for media. |
| NemoChonk Flash | **Preview** Profiles: `nemochonk-flash-4card`, `nemochonk-flash-4card-mtp`, `nemochonk-flash-iq3r-4card`, `nemochonk-flash-pruned-4card`, `nemochonk-flash-pruned-iq3r-gptq-4card` | Four cards. Both pruned files accept pictures. |
| NemoChonk Nano IQ2R-XL | **Preview** Profiles: `nemochonk-nano-iq2r-xl-df2-1card`, `nemochonk-nano-iq2r-xl-df2-2card` | One or two cards with DFlash2 and pictures. |
| NemoChonk Nano KTQ V1-Next M382 | **Preview** Profiles: `nemochonk-nano-ktq-next-m382-2card`, `nemochonk-nano-ktq-next-m382-4card` | [HEPH experts and MTP](../docs/NEMOCHONK.md#nano-ktq-v1-next-m382), pictures in RAM, eight slots. |
| NemoChonk Nano H385 | **Preview** Profiles: `nemochonk-nano-ktq-2card`, `nemochonk-nano-ktq-2card-mtp` | Two cards with pictures. The MTP profile uses adaptive drafting. |
| Qwen4 35B | **Preview** Profiles: `qwen4-35b-1card-ktq-m464`, `qwen4-35b-iq6r-1card-mtp` | One card. Check the file and draft head before starting. |

### Qwen3.8-27B IQ4R-L-V4

The recommended container has a vision tower. Audio requests return HTTP 501 because it has no
audio encoder.

`StillDeadcode/qwen3.8-27b-iqr-v4`.

**Qualified** on 1 card: 8K and 32K x 4, DFlash2 or plain (`-Draft off`), bf16 or i8 KV; text, tools, pictures, video. Profile: `qwen27-preview` (it serves five at once from 0.4.1, the speed card's limit; five is not soaked)

The 0.4.2 follow-up alternated five fresh loads of the 0.4.1 package with five of 0.4.2 on one R9700. The median paired changes were −0.7% for one request, −2.6% at four concurrent requests and +0.1% for cold 8K prefill. All three stayed within the fast pass's 3% cutoff. The initial single-request slowdown did not recur.

Not run on 2 or 4 cards.

### Qwen3.8-Flash-Next IQR-V4

`StillDeadcode/qwen3.8-next-flash-iqr-v4`, 113 GiB.

For video questions, ask about specific moments or transitions. On the two-card profile, a prompt
asking for the start and end colours identified both colours in order. A broader greedy request to
list the colours in the same clip could repeat the first colour until the generation limit, with
drafting on or off.

The IQR-V4 container has no audio encoder. Audio requests return HTTP 501 on all layouts.

**Preview** on 1 card: upstream's one-card settings (4 x 200K, int8 KV, MTP 3, a 1 GiB prefix cache, experts tiered to a 43,000 MiB pinned host pool, 4,096-token prefill steps) with the n-gram table read from the file (`ngram-placement: disk`). It fits Windows' one-card pin limit (about 97.7 GiB): 43.2 GiB of pinned pools, about 42 GiB of experts read from host memory. Loads in about 20 s from a warm file cache, 30.4 GiB of the card; available host memory falls by about 50 GiB while it serves. Chat, Responses, Messages, streaming, tools and a picture pass. A benchmark: about 63 tok/s combined single-stream decode (57-76 by category) and about 56 tok/s in all with one request or four (about 15 a stream at four): decode is bound by the link that carries the pooled experts, whatever the batch. Prefill streams the same experts: about 825 tok/s at a 1K prompt, 990 at 2K and 1,910-2,040 at 4K-6K; time to first token about 0.8 s. The 1 GiB prefix cache holds about 75K tokens. Not soaked; stop under load and concurrency qualification unchecked. Profile: `flashnext-1card`

**Preview** on 2 and 4 cards. The [Looper](../docs/LOOP.md) adapter repeats layers 16–31 with separate state for each pass. Profiles: `flashnext-2card-looper`, `flashnext-4card-looper`

**Supported** on 2 cards: upstream's two-card settings, tuned, on the exact wire (8 sequences, 256K, int8 KV, MTP, prefix cache, experts tiered to host memory, 6,144-token prefill steps). The eight requests share a KV cache of about 262K tokens: one full-length context fills it ("Context, slots and the KV cache"). A lost write is re-sent, at about 4% of single-stream decode (known issue 1); the re-send and stop were checked at 6,144-token steps. Both profile names use the five-round ceiling and three-round greedy fallback for single requests. Long-run stability is unproven on the current profile. Profiles: `flashnext-2card`, `flashnext-2card-depth3`

**Supported** on 4 cards: every expert on the cards (`placement: all_vram`); soaked at 32K x 8, int8 KV, MTP on its earlier settings, before the four-card re-send and stop (known issue 1). Its tuned settings, 256K x 8 (a shared KV cache of about 919K tokens, 3.5 full-length contexts), a bf16 KV cache and 6,144-token prefill steps, passed fault-injection, serving and limited stop checks. MTP drafting with an adaptive depth up to 5 on four cards was added after those checks: it measured about 13% faster single-stream decode on four R9700s, with prefill unchanged and greedy output identical to the earlier fixed depth of 3 on the tested prompts. When the cards' PCIe links differ, the large four-card exchanges give their reduce work to the fastest links (`BRILLIANCE_AR4_SHARD_WEIGHTS`, `auto` by default), with the same output bits as an even split. Long-run stability is unproven on the current profile; its stops are bounded without CPU load beside them, and a stop beside a large build is untested. Profile: `flashnext-4card` (known issues 8 and 12)

### Qwen3.8-Flash-Next IQR-V4 on PP2×TP2

The `profiles/flashnext-pp2tp2.yaml` splits the 48 layers between two
TP2 pairs. The first pair reads the n-gram table from the container. The second pair samples the
output tokens. The profile uses int8 KV, up to 16 requests and a 131,072-token limit per request.
It starts with drafting off. For native MTP, set `num-speculative-tokens: 3` in a copy of the profile.

From the unzipped folder, with Python 3 on PATH and the Flash-Next container already on disk, run
the following. Replace the two bus lists with those on your machine and put the second stage on
the faster pair.

```powershell
.\tools\serve-pipe.ps1 -Profile flashnext-pp2tp2 -First '6,32' -Last '3,9' -Model 'C:\models\flashnext.rad'
.\tools\serve-pipe.ps1 -Stop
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

Static YaRN.

**Runs** on 2 cards: loads and retrieves at 500K and 520K tokens; 512K x 2, int8 KV, MTP ([Context, slots and the KV cache](#context-slots-and-the-kv-cache)). Profile: `flashnext-2card-512k`

### MiniCPM5-2B IQ8R

`StillDeadcode/minicpm5-2b-iq8r`.

**Qualified** on 1 card for the local first run and tested text and tool APIs. Cancelling an active decode is unverified. Eight requests at once since 0.4.2 (four before; qualified at four, eight not soaked): the 0.4.1 speed card's check measured 1,669 tok/s in all at eight against 982 at four, the KV cache holds 8.0 full-length (32K) sessions and the card peaks at about 14.8 GiB; greedy text is identical to four (checked 2026-12-07 against 0.4.1's profile on the 0.4.1 package: 8 of 8 golden prompts). On the CPU kernels with drafting off (`-Cpu`), it is **Preview** (known issue 10). Profile: `minicpm5-2b-1card`. [Qualification evidence](#qualification-evidence)

### Inkling 2 Mini IQ4R-V4 + DFlash2

`StillDeadcode/inkling-2-mini-iq4r-v4`, `inkling-2-mini-iq4r-v4.rad`, 14.43 GiB.

**Preview** on 1 card: the one form radiance 2.3.0 serves Inkling 2 in (IQR-V4 experts, incoai's DFlash2 drafter). Chat, Responses and Anthropic Messages, whole and streamed, tools (typed arguments, several calls, round trips) and a picture pass the API checks on Windows, and malformed requests are refused; not soaked. 128K x 4, int8 KV, DFlash2 seven deep on an adaptive window. Since 0.4.2 the checkpoint slots keep the drafter's window (`checkpoint-draft-window: true`), so a prefix hit restores it. The 0.4.2 fast pass turned prompt copies back off after measuring 137.6 tok/s at one request with `draft-hybrid: on`, 3.4% below 0.4.1. The earlier containers (`inkling-2-mini-iq8r.rad`, `inkling2-mini-i8-vl-dspark.rad`) are refused by name since 2.3.0 ([deprecated models](#deprecated-and-unsupported-models)). Profile: `inkling2-mini-iqr-v4-1card`

The profile's reasoning effort `none` does not mean no reasoning: the model still reasons before it answers, about 30 tokens before a short sum and 290-760 before a 150-word explanation (2026-12-13), and a client's `max_tokens` counts it. At 400 such a request can end at the limit with no answer text; send 2000 or more. The reasoning's length varies between repeats with the drafter on (known issue 5); with `-Draft off` it repeats exactly.

The follow-up with prompt copies off recovered 142.5 tok/s for one request. The 2026-12-11 speed card measured 142.5 at one request, 355.4 at the profile's four slots and 520.0 at eight on a profile copy with `max-num-seqs: 8`.

Not run on 2 cards.

### Qwen3.8-27B IQ8R-V4

`StillDeadcode/qwen3.8-27b-iqr-v4`, `qwen3.8-27b-iq8r-v4.rad`, 27.58 GiB.

**Soak-clean** on 1 card: 16K x 4, int8 KV, DFlash2 (26.67 GiB of weights leave about 3 GiB of cache: 55,616 tokens, 3.4 full-length contexts). Profile: `qwen27-iq8r-1card`

**Soak-clean** on 2 cards: 32K x 4, DFlash2. Profile: `qwen27-iq8r-2card`

Not run on 4 cards.

### EmbeddingGemma 2 bf16

`google/embeddinggemma-2`, converted with `rad-convert`, 1.40 GiB.

**Qualified** on 1 card: `/v1/embeddings` for text, pictures, video and audio, up to 8,192 tokens an input, 64 sequences, on one card. Also checked on the CPU kernels: across 17 comparison vectors the CPU and the card agreed to a cosine similarity of at least 0.999866 (close, not identical). Profile: `embeddinggemma2-1card`

### Qwen3-ASR 1.7B bf16

`Qwen/Qwen3-ASR-1.7B-hf` as it ships, 4.09 GB.

**Qualified** on 1 card: `/v1/audio/transcriptions` (5 formats, 4 response forms, past 30 s cut at pauses) and `/v1/realtime`, 16 sequences. Profile: `qwen3-asr-1card`

### Nemotron 3.5 Rerank 8B BF16

`nvidia/Nemotron-3.5-Rerank-8B-BF16` @ f88f8d91 as it ships, 16.78 GB.

**Qualified** on 1 card: `/rerank` and `/v1/rerank`, text and picture documents, 32,768 tokens a pair. Profile: `nemotron-rerank-1card`; its `-Fetch` fetches the whole folder (no `.rad`) and serves it

### SDXL base 1.0 bf16

`stabilityai/stable-diffusion-xl-base-1.0`, the single-file checkpoint converted with `rad-convert`, 6.39 GiB.

**Qualified** on 1 card: `/v1/images/generations`; a seed repeats its picture byte for byte; `/v1/images/edits` answers 501. Profile: `sdxl-1card`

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
.\serve.ps1 ideogram-46-dev-iq8r-v4-1card -Fetch -Bus 3
```

If you already have the Radiance 2.9 file, pass its full path with `-Model`.

```powershell
.\serve.ps1 ideogram-46-dev-iq8r-v4-1card -Model 'C:\models\ideogram-4.6-dev-iq8r-v4-radiance-2.9.rad' -Bus 3
```

In Brilliance Desktop, open **Local Models**, select **All**, and search for
`ideogram-46-dev-iq8r-v4-1card`. Choose **Download & load**, or paste or browse to the local
`.rad` path and choose **Load model**. [Desktop guide](DASHBOARD.md#load-a-model)

The earlier Radiance 2.8 container uses the matching experimental plugin and HIP kernels.
The Ideogram Non-Commercial Model Agreement and Acceptable Use Policy apply to both containers.
[Model terms and modification notice](TERMS-OF-USE.md#ideogram-46-dev-pictures)

### LTX-2.5 distilled IQ8R

`StillDeadcode/radiance-ltx-2.5-distilled-iq8r`, `ltx-2.5-distilled-iq8r.rad`, 36.86 GiB; gated, LTX-2.x Community License.

**Qualified** on 1 card for standalone `/v1/videos` text and image-reference jobs and in-progress cancellation with Windows Media Foundation H.264 (`h264_mf`). AMD AMF encoding is not yet qualified. Its Gemma text encoder (14.00 GiB) and token embedding (1.88 GiB) are pinned in host memory: the DiT and the activation arena fill the card. A profile of your own may leave out `vision-tower-placement: ram`: the engine then moves the encoder to host memory itself and says so in the log. Profile: `ltx-2.5-1card`. [Qualification evidence](#qualification-evidence)

### Gemma 4 31B a4

`keptn/gemma4-31b-a4`, `gemma4-31b-a4.rad`, 19.95 GiB.

**Qualified** on 1 card: chat, Responses and Anthropic Messages, whole and streamed; tools; pictures and video; 32K x 2, bf16 KV, MTP; thinking off by the profile, as for the 12B (a request turns it on). Audio is refused with a 501. Speed not yet measured. Profile: `gemma4-31b-1card`

Not run on 2 or 4 cards.

### Gemma 4 12B i8g

`keptn/gemma4-12b-i8g`, `gemma4-12b-i8g.rad`, 13.79 GiB.

**Qualified** on 1 card: chat, Responses and Anthropic Messages, whole and streamed; tools; pictures, audio and video; 32K x 4, bf16 KV, MTP; thinking off by the profile, as the container's card sets it (a request turns it on). Speed not yet measured. Profile: `gemma4-12b-1card`

### Qwen-Image 2.1 IQ8R

`StillDeadcode/radiance-qwen-image-2.1-iq8r`, `qwen-image-2.1-iq8r.rad`, 16.13 GiB; Qwen's research licence, non-commercial.

**Qualified** on 1 card for generation: `/v1/images/generations`, PNG, JPEG and WebP; a seed repeats its picture byte for byte; `n` gives seeds s, s + 1, ...; sizes from 512x512 to the default 2048x2048 on one card, a size off the model's grid rounded down; `response_format: url` is refused with a 400. Edits (`/v1/images/edits`) work for most seeds; see known issue 13. Profile: `qwen-image-1card`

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

**Qualified** on 2 cards: chat, Responses and Anthropic Messages, whole and streamed; tools; pictures and video; 32K x 4, int8 KV, MTP; the weights fit the two cards, so no expert is read from host memory. It thinks before answering by default: a client's token limit counts the reasoning too. With `tool_choice: "required"` it can repeat its call; send `parallel_tool_calls: false` for exactly one. Audio is refused with a 501. Speed not yet measured. Profile: `qwen36-35b-2card`

Not run on 4 cards.

### Nemotron 3.5 Bolt

**Preview** on one card. Profiles: `nemotron-bolt-e4b-i8g-1card`, `nemotron-bolt-e4b-i8g-1card-fixed`, `nemotron-bolt-e4b-a4-1card`

Both E4B variants use bf16 KV. I8G verifies an adaptive prefix of seven drafts. The fixed control and A4 verify the full block.
`nemotron-bolt-e4b-i8g-1card` backs eight full 65,536-token sessions with 524,304 KV tokens.
`nemotron-bolt-e4b-a4-1card` backs four with 262,160 KV tokens. Peak VRAM on an R9700 was
24.85 GiB for I8G and 14.38 GiB for A4. The Windows checks covered fixed greedy replies, a tool
round trip, pictures, video and audio. The publisher's mean KL against BF16 was 0.00275 for I8G
and 0.0537 for A4. [E4B I8G model card](https://huggingface.co/keptn/nemotron-3.5-bolt-e4b-i8g)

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

NVIDIA's Nemotron-Labs-Cascade-3-30B-A3B, a 52-layer hybrid of Mamba-2, attention and mixture-of-experts layers, under the OpenMDW License Agreement 1.1. Text and tools; no drafter.

**Preview** on one card. Profiles: `nemotron-cascade-3-30b-iq6r-1card`, `nemotron-cascade-3-30b-iq4r-1card`

- **`nemotron-cascade-3-30b-iq6r-1card`** (recommended for one card) serves [kr4ckhe4d's IQ6R](https://huggingface.co/kr4ckhe4d/Nemotron-Labs-Cascade-3-30B-A3B-Radiance-IQ6R), `cascade3-iq6r.rad`, 24.39 GiB, with the built-in `nemotronh` architecture: 6-bit experts, int8 linears, bf16 KV. The file was calibrated on chats from HuggingFaceH4/no_robots (CC-BY-NC-4.0), as [its model card](https://huggingface.co/kr4ckhe4d/Nemotron-Labs-Cascade-3-30B-A3B-Radiance-IQ6R) says. The weights take 23.37 GiB of VRAM and the KV cache 6.18 GiB: 1,048,704 tokens, four full 262,144-token sessions. Peak VRAM was 30.52 GiB, and the process pinned 6.55 GiB of host memory.
- **`nemotron-cascade-3-30b-iq4r-1card`** serves [freqmodn's IQ4R-V4](https://huggingface.co/freqmodn/Cascade-3-30B-A3B-rad-iq4r-v4), `nmcasc-iq4r-v4.rad`, 18.68 GiB, with freqmodn's `nemotronnano` plugin, which runs on one card only: 4-bit experts, bf16 for the rest, int8 KV. The weights take 17.65 GiB of VRAM and the KV cache 3.23 GiB: 1,048,832 tokens, four full 262,144-token sessions. Peak VRAM was 21.74 GiB, and the process pinned 6.55 GiB of host memory.

Checked with both profiles on one R9700 (2026-12-20, -20% / -20 mV / 2518 MHz): Chat Completions, Responses and Messages, whole and streamed; a reply with thinking on; a typed tool call and a tool round trip; four requests at once; a clean stop. Each loaded in under 11 s.

Speed card on one R9700 (2026-12-20, the same tuning), tok/s for one request, then the totals at two and four streams: IQ6R 135.5, 208.6 and 322.4; IQ4R-V4 109.1, 183.0 and 305.0.

The IQ6R file also loaded and passed the same checks on two and on four R9700s, with copies of its profile that change only `tp`. No multi-card profile is shipped, and no multi-card speed was measured. Not run: long prompts, a soak, pictures (the model has none).

Thinking is off by default. To enable it on a request, send
`"chat_template_kwargs": {"enable_thinking": true}`. The completion token budget includes
the reasoning. The template has no reasoning levels.

### Relic-Y2K-20B-Chat

**Preview** on 1 card with 32 GiB VRAM. Profile: `relic-y2k-20b-iq8r-v4-1card`

Select **Relic-Y2K-20B-Chat** in Desktop or run this command in the package
folder to download the [19.80 GiB IQ8R-V4 conversion](https://huggingface.co/dad-vibes/ChatY2K-IQ8R-V4-Radiance/tree/bfd2e2d36329f412dee3700325c81f053902ef8d) and start the server.

```powershell
.\serve.ps1 relic-y2k-20b-iq8r-v4-1card -Fetch
```

Already have `relic-y2k-20b-chat-iq8r-v4.rad`? Select it in Desktop or replace
`-Fetch` with `-Model 'C:\models\relic-y2k-20b-chat-iq8r-v4.rad'`.
This conversion of the [General Reasoning checkpoint](https://huggingface.co/GeneralReasoning/Relic-Y2K-20B-Chat/tree/cbaa70b4916569483293b65ea74b383b87b7364f)
uses the `relicy2k` plugin, BF16 KV cache and no drafter. The repository was
`dad-vibes/Relic-Y2K-20B-Chat-IQ8R-V4-rad` before; a copy fetched under that name is found and used where it is,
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
245.65 GiB assembled file. Select that file in Local Models or use the server command
below, replacing the path. Never point a profile at an individual part.

```powershell
.\serve.ps1 nemosand-nano-2card -Model "D:\models\NemoSand-Nano-KTQ_H385-Q8_0-Radiance.rad"
```

The joined file has 263,769,780,560 bytes. SHA-256
`4aaa3a0face14fc710a5811d09198007b748df032f70adfe1a2ff3e42b39e896`.
The plugin reads Q8_0 rows from the mapped table. Keep it on fast local
storage. The 8 GiB host pool is separate from the mapped file and its cache.
Use one process, exact transfers and BF16 KV. In `nemosand-nano-2card` up to eight text
requests share a 512-token batch limit with 4,096 tokens per slot and no prefix cache.
`nemosand-nano-2card-no-draft` is the same without drafting. Vision and tools are unqualified.

For long prompts and multi-turn chats use `nemosand-nano-2card-long`: two slots of 131,072
tokens with the prefix cache on. It was checked with one prompt of 128,606 tokens and with two
76,300-token prompts at once, using 26.94 GiB on each card at most. Later turns of those chats
reused the cached part of the prompt. Recall was checked with one planted code per prompt.
Quality on long prompts was not evaluated.
Releases up to 2026.12.22 refuse more than 32,768 tokens per slot and any prefix cache.

`nemosand-nano-4card` and `nemosand-nano-4card-no-draft` keep the two-card settings on four cards. The
backbone file carries no four-card draft shortlist, so four cards draft without the shortlist
rerank that two cards use. The check prompts got the same final answers on two and four cards; reasoning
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

An IQ8R Nano file, including one you convert with the shipped IQ8R recipes, runs on
one or two cards only: four cards refuse its `gdp_out` split. Convert natively for four cards.
Pass `--max-spec 2` to `rad-convert` to keep the MTP draft head that drafting profiles need.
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

`ling-3.0-flash-sante-w4a8.rad`, 64.10 GiB, from [`keptn/ling-3.0-flash-sante-w4a8`](https://huggingface.co/keptn/ling-3.0-flash-sante-w4a8/tree/6bd26bf59df74389c47b48657397e662d76006e9).

**Preview** on 2 cards with one full 65,536-token session. Profiles: `ling-sante-w4a8-2card`, `ling-sante-w4a8-2card-depth2`

Experts outside VRAM use a 16 GiB pinned pool. Peak VRAM was 29.53 GiB per card. Decode reached
120.0 tok/s. Cold prefill reached 5,002 tok/s at 2K and 4,108 at 8K.

**Preview** on 4 cards with eight full 65,536-token sessions. Profiles: `ling-sante-w4a8-4card`

All routed experts stay in VRAM. Depth two beat depth three on all three 5,000-token
prompts. Median decode rose from 160.77 to 167.14 tok/s, with identical output on each pair.
The fourth card peaked at 21.78 GiB. The earlier eight-request results used depth three.

`ling-3.0-flash-sante-exl3-v3-m300.rad`, 47.70 GiB, from [`keptn/ling-3.0-flash-sante-exl3`](https://huggingface.co/keptn/ling-3.0-flash-sante-exl3/tree/c9dea325a01067f48c0dfb976fccee93a09f2fb2).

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

`davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2`, `qwen4-35b-a3b-iq4r-v4-df2.rad`, 39.85 GiB; RadixArk's DFlash2 drafter merged in.

**Preview** on 1 card. [HC-Cascade](../docs/HC-CASCADE.md) adds an expert hop during reasoning. Prompt prefill and the final answer follow the standard graph. Profile: `qwen4-35b-1card-df2-hc-cascade`

**Preview** on 1 card: 200K x 4, int8 KV, a 2 GiB prefix cache, 32 checkpoint slots that also keep the drafter's window, DFlash2 at depth 7, verifying prompt copies too (`draft-hybrid: on`; in `qwen4-35b-1card-df2-fixed` since 0.4.2, its greedy text unchanged, checked 2026-12-07 against 0.4.1's profile on the 0.4.1 package: 8 of 8). The card peaked at about 28.7 GiB. Greedy text and log-probabilities are bit-identical on two different cards and with the n-gram table read from the file or pinned in RAM. Acceptance on the checked prompts about 42-47% with the adaptive window and about 30% at a fixed depth 7 (Radiance 2.6). The adaptive window follows the measured step cost, so its greedy text can vary between runs; the fixed window repeats exactly, including JSON-schema and tool replies (two passes on each of two fresh servers, token for token). Profiles: `qwen4-35b-1card-df2`, `qwen4-35b-1card-df2-fixed`

Use adaptive DFlash2 for one or two cards. On Radiance 2.13, both defaults
identified two different pictures, followed the order of colors in two reversed
videos and handled tool calls. The one-card profile selected RadianceQwen4 and
served four simultaneous requests. Two cards used stock kernels and served eight.

Leave the 19.07 GiB n-gram table on the drive by default. With the table read
into the file cache before serving, one request reached 195.7 tok/s on one
R9700 and 274.3 on two in the second pass (−25% power,
−25 mV, −400 MHz core, 2518 MHz VRAM). Pinning the table on two cards reached
265.0 tok/s and added 8.3 seconds to startup compared with preloading the cache.
These figures describe a cached table. Cold reads depend on storage.

**Preview** on two cards with eight slots, 200K context and the same IQ4R DFlash2 container. Profiles: `qwen4-35b-2card-df2`, `qwen4-35b-2card-df2-fixed`, `qwen4-35b-2card-df2-fixed-ctl`, `qwen4-35b-2card-df2-fixed-q4p`

The adaptive two-card profile and its `-fixed` control read the 19.07 GiB table into the Windows file cache
before serving when the table and the 6 GiB reserve fit. Windows can reclaim that memory.
This took 7.7 seconds on a system with slow uncached reads. Set `ngram-warm: false` for
a shorter start if the file is already cached or you only need a short session.

The default varies verification length for throughput. Greedy text can change across starts. Use the fixed profile for a seven-token window or the fixed CTL and Q4P profiles to compare the stock kernel list with RadianceQwen4. The plugin profile requires its own server.

On 4 cards: only as the [2xTP2 pipeline](#qwen4-35b-a3b-iq4r-v4--dflash2-as-a-2xtp2-pipeline), since 2026.12.13.

### Qwen4-35B-A3B IQ4R-V4 with MTP

`davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4`, `qwen4-35b-a3b-iq4r-v4.rad`, 39.80 GiB; the same base weights as the DFlash2 container.

**Preview** on 1 card: as above with the model's MTP head, depth 2 (acceptance about 64% on the checked prompts); the card peaked at about 29.4 GiB. Prompt copies (`draft-hybrid: on`) since 0.4.2: checked 2026-12-07 against 0.4.1's profile on the 0.4.1 package, 6 of 8 golden prompts token-identical, one parting at token 248 of 256 where the adaptive window meets a near-tie, both answers correct. Profile: `qwen4-35b-1card-mtp`

Not run on 2 or 4 cards.

### Qwen4-35B-A3B IQ8R

`davetha/Qwen4-35B-A3B-Radiance-IQ8R`, `qwen4-35b-a3b-iq8r.rad`, 54.52 GiB.

**Preview** on 2 cards: 200K x 8, int8 KV, MTP 3, 32 checkpoint slots (since 2026-12-05; the container's README has none), prompt copies (`draft-hybrid: on`, since 0.4.2; greedy text unchanged, checked 2026-12-07 against 0.4.1's profile on the 0.4.1 package: 8 of 8); about 29.1 GiB a card. Profile: `qwen4-35b-iq8r-2card`

Not run on 4 cards.

### Qwen4-35B-A3B IQ8R + DFlash2

`StillDeadcode/qwen4-35b-a3b-iq8r-rtn`, `qwen4-35b-a3b-iq8r-df2.rad`, 54.20 GiB.

**Preview** on 2 cards: 200K x 8, int8 KV, 32 checkpoint slots, DFlash2 adaptive with prompt copies (`draft-hybrid: on`, since 0.4.2: checked 2026-12-07 against 0.4.1's profile on the 0.4.1 package: 7 of 8 golden prompts token-identical, one summary worded differently from its sixth token where the adaptive window meets a near-tie, both correct); about 28.3 GiB a card. The 0.4.2 fast pass measured 755 tok/s total at eight requests, 4.7% below 0.4.1 in that run. Turning prompt copies off in a follow-up did not recover throughput. With the drafters off its greedy output is bit-identical to davetha's IQ8R. Profile: `qwen4-35b-iq8r-df2-2card`

On 4 cards: no profile. The 2xTP2 pipeline (next section) served this file until 0.4.6; since 2026.12.13 it serves davetha's IQ4R-V4 + DFlash2.

### Qwen4-35B-A3B IQ4R-V4 + DFlash2 as a 2xTP2 pipeline

The same file served by two processes, each a two-card stage: layers 0-19 on one pair, layers 20-39 with the head and the DFlash2 drafter on the other. There is one copy of the weights, and a small proxy in front sends each request to both stages and returns the second stage's answer. The design is hugypufy's pp2xtp2 (Apache-2.0), ported to Windows.

`davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2`, `qwen4-35b-a3b-iq4r-v4-df2.rad`, 39.85 GiB: the file `qwen4-35b-1card-df2` serves, with RadixArk's DFlash2 drafter merged in. Until 0.4.6 the profile named StillDeadcode's IQ8R + DFlash2 (54.20 GiB, the same drafter); both carry the drafter's taps at layers 19-35, so the cut at layer 20 is unchanged.

**Preview** on 4 cards: 16 x 140000, int8 KV, DFlash2 at a fixed depth.
- **Start and stop:** From the unzipped package, run `tools\serve-pipe.ps1 -Profile qwen4-35b-pp2tp2 -First <first-pair-buses> -Last <last-pair-buses>` and add `-Model` with the local container path. Use `-Stop` to stop it. Put the second stage, which carries the head and the drafter, on the two fastest-linked cards. The proxy needs Python 3 and listens on loopback unless `-Listen` says otherwise.
- **Checks with this file:** a launch from the profile's own path (both stages up, one answer, drafting on, a clean stop: 2026-12-13), and before it, through `-Model`, two identical greedy answers and four requests at once through the batch split (2026-12-13). With StillDeadcode's IQ8R in 0.4.2, greedy output was identical to `qwen4-35b-iq8r-df2-2card` at the same settings, in tokens, logprobs, text and tool calls (18 of 18 golden requests); that comparison has not been rerun with the IQ4R-V4 file.
- **Memory:** about 13.7 GiB a card on the test machine (IQ8R: about 17.6).

When to use it: long prompts and many concurrent users. Measured in 0.4.2 with StillDeadcode's IQ8R file, and not yet with the IQ4R-V4 file, on the test machine, R9700s at -20% power and -50 mV, all figures as tokens a second:

| Measure | Two-stage pipeline (4 cards) | Two-card stock (`qwen4-35b-iq8r-df2-2card`, same settings) |
|---|---|---|
| Prompt, 8K / 32K / 128K tokens | 13,199 / 15,201 / 15,293 | 9,941 / 10,603 / 10,262 |
| First token of a 128K prompt | 8.6 s | 12.8 s |
| Generation, 1 / 4 / 16 streams (total) | 168.7 / 536 / 1,155 | 189.4 / 468 / 911 |

Not for single-user chat: one stream generates about 11% slower than the two-card profile, because every step crosses between the stages twice. For comparison, one card with davetha's IQ4R-V4 (`qwen4-35b-1card-df2`, the file the pipeline now serves) measured 9,038 / 8,950 / 8,680 on the same prompts, 188 for one stream, 454 at 4 and 975 at 16.

Its limits:
- A client that disconnects does not cancel its request: the request runs to its `max_tokens`.
- Both stages start and stop together; one stage alone is refused.
- It runs with neither one process a card nor `--chunk-slices`.
- A stage still running 45 s after it stopped serving saves its stacks and stays for the operator (`BRILLIANCE_PIPE_LAST_RESORT`, off).

### Qwen4-35B-A3B IQ4R-v4, rkcth's

`rkcth/Qwen4-35B-A3B-Radiance-IQ4R-v4`, `qwen4-35b-a3b-iq4r-v4.rad`, 40.50 GiB.

**Preview** on 2 cards: 200K x 12, int8 KV, MTP 3 with prompt copies (`draft-hybrid: on`), 32 checkpoint slots (the container's README has none); about 21.7 GiB a card at eight requests. Compared with the 0.4.1 profile, greedy text matched, but prompt copies can change log-probabilities slightly because verification rounds differently with a different row count. The KV cache held twelve full-length (200K) sessions on the test machine. Profile: `qwen4-35b-iq4r-2card`

Not run on 4 cards.

### Qwen4-35B-A3B KTQ-v1 m464, keptn's

`keptn/qwen4-35b-a3b-ktq` revision f23af8e6, `qwen4-35b-a3b-ktq-v1-m464-dflash2.rad`, 41.65 GiB: 4.64-bpw EXL3-V3 trellis routed experts, a rotated int8 trunk, an int8 DFlash2 drafter; Apache-2.0. Served by the `qwen4_ktq` architecture and the ktqi kernels (keptn42's radiance-ktq), new in 0.4.2.

**Preview** on 1 card: more accurate than the recommended file, and slower. Settings as `qwen4-35b-1card-df2` (200K x 4, int8 KV, 2 GiB prefix cache, 32 checkpoint slots) with keptn's drafting: DFlash2 at a fixed depth 7, coupled, traversal verify. It loads in about 11 s and every greedy check answered correctly. Measured on one R9700 against `qwen4-35b-1card-df2` (davetha's IQ4R-V4):
- Accuracy: KL against davetha's IQ8R, served with a bf16 KV cache, over 28,241 positions of 12 documents, drafting off, both files at int8 KV. Mean 0.0228 against 0.0303, p99 0.271 against 0.356, top-1 agreement 94.03% against 93.46%.
- Decode: 26% slower for one request and 25% slower at four. With the recommended profile's own drafting settings it is no faster: the trellis experts cost more a step.
- Prefill: 8-9% slower at 8K and 30K tokens.
- VRAM: the card peaked at 30.4 GiB. It needs a whole card, and on the test machine's fourth card, held to 31.1 GiB, it has 0.7 GiB of margin.

Not soaked. The repository's other KTQ files (m325 to m614) were not checked. The recommended Qwen4 profile is unchanged. Profile: `profiles\qwen4-35b-1card-ktq-m464.yaml`

Not run on 2 or 4 cards.

### Qwen4-35B-A3B IQ6R with MTP, gostar77's

The original download was removed, so the IQ6R profile was skipped in 0.4.4 validation. If you
already have the container, use its existing profile with `-Model <path>` to point to your local copy.

Historical container: `gostar77/qwen4-35b-a3b-iq6r-radiance` revision 48c810d6, `qwen4-35b-a3b-iq6r-mtp.rad`, 67.53 GiB. It used about 6-bit GPTQ trellis routed experts (38 outlier experts kept BF16), a rotated int8 trunk, BF16 hyper-connections and router, the full BF16 n-gram table (38.15 GiB, read from host memory), the vision tower and Qwen's 12-07 MTP weights; Apache-2.0. It was introduced in 0.4.2. The repository's `-df2` file (the same weights with a DFlash2 drafter) was not checked.

**Preview** on 2 cards in 0.4.2. Profile: `qwen4-35b-iq6r-2card-mtp`. The container loaded in about 10 s and every greedy check answered correctly on both layouts. With `num-speculative-tokens: 2` and `draft-window: fixed` greedy text repeated exactly; the profiles' adaptive window can change it between runs. Measured 2026-12-07 on R9700s at 240 W:
- **Accuracy:** KL against davetha's IQ8R, served with a bf16 KV cache, over 28,241 positions of 12 documents, drafting off. Mean 0.0189 at int8 KV and at bf16 KV, against 0.0303 for the recommended IQ4R-V4 file and 0.0228 for KTQ m464. p99 0.219 against 0.356. Top-1 agreement 94.4% against 93.5%.
- **1 card** (`qwen4-35b-iq6r-1card-mtp`): 40K x 4, int8 KV, MTP up to 4 drafts with the adaptive window, the vision tower pinned in host memory. The card peaked at 29.8 GiB; 32 requests at 8K do not fit. Against `qwen4-35b-1card-df2` on the same card:
  - Decode is 6% slower for one request on code (239-242 tok/s) and 12% slower on stories. At four requests it is 11% slower.
  - Prefill is 4-5% slower.
  - The MTP head accepts more drafts, but each step is longer, because the 6-bit experts are 24 GiB against 16.4.
- **2 cards** (`qwen4-35b-iq6r-2card-mtp`): 128K x 16, int8 KV, 6,144 batched tokens. Each card peaked at 30.0 GiB. Against `qwen4-35b-1card-df2` on one card:
  - Decode for one request is 26% faster on code (318) and 13% faster on stories.
  - Prefill is 17-23% faster (about 10,000 tok/s at 8K and 32K).
  - In all it reaches 1,364 tok/s at 16 requests and 1,835 at 32 requests of 8K. It uses twice the cards.
- **Drafting settings measured on 1 card:** MTP 2 fixed, MTP 3 fixed, MTP 6 with `draft-depth: adaptive`, coupling off, and prompt copies (`draft-hybrid: on`). None was faster than the profile's setting.
- **N-gram table:** `ngram-placement: ram` locks a 38 GiB copy. It measured about 5% faster at an 8K prefill, with the same decode.

The two-card layout was the 0.4.2 recommendation. At eight simultaneous requests in the earlier
comparison, IQ6R was 28% faster than IQ8R MTP and 16% faster than IQ8R DFlash2 on two cards.
The one-card IQ6R variant is `qwen4-35b-iq6r-1card-mtp`. The checks covered text and
tools on one and two cards. They omitted pictures, soaks and four-card runs.

For the 0.4.4 rebase, Eniga's separate Qwen4-35B-A3B GPTQ IQ8R container passed a native MTP
functional check on two cards with an 8K context and explicit model override.

### Muse Glimmer 30B IQ8R with its DFlash drafter

`StillDeadcode/muse-glimmer-30b-iq8r-dflash`, `muse-glimmer-30b-iq8r-dflash.rad`, 35.66 GiB; Apache 2.0 and Meta's usage policy.

**Preview** on 2 cards: 32K x 4, int8 KV, the DFlash drafter on with prompt copies (`draft-hybrid: on`, since 0.4.2; greedy text unchanged, checked 2026-12-07 against 0.4.1's profile on the 0.4.1 package: 8 of 8); about 20.6 GiB a card; loads and answers a picture question. New in 0.4.0. Profile: `muse-glimmer-30b-2card`

Not run on 4 cards.

### Muse Glimmer 1.5 30B KTQuant v2.2 M595

**Preview** and recommended on one or two 32 GiB cards. Profiles: `muse-glimmer-1.5-30b-ktq-1card-m595`, `muse-glimmer-1.5-30b-ktq-2card-m595`. Both use the [same 26.68 GiB file](https://huggingface.co/ktquant/muse-glimmer-1.5-30b-ktq/tree/a2ace7fe31e40f991c7fb1d3c4606fa56e6c86c4). The filename still says `ktq-v1`. Revision 2.2 uses a padded output head that needs the bundled radiance-ktq r0.7.8 plugins. The file includes DFlash2 and a BF16 image and video encoder. Apache 2.0 and Meta's Muse Glimmer Usage Policy apply.

On one card the encoder runs in system RAM and the KV cache uses int8. On two cards the encoder stays in VRAM, the cache uses BF16 and the cards exchange data through host memory. Both profiles default to high reasoning effort. Eight slots share the available cache, with a limit of 1,048,576 tokens per request.

**Repeated screenshots.** Glimmer can reuse the encoded rows of an unchanged still image even when the prefix cache ends inside that image. Keep the same HTTP connection or use a stable, distinct session ID per conversation. Reuse requires matching request identity, image data and layout. A changed image, a new anonymous connection or an evicted entry can require a fresh encode. Video follows its usual path. The cache can hold up to 256 MiB per engine by default. Set `RADIANCE_DS41_VISION_MIB=0` to disable it. This budget is separate from the prefix cache.

With vision in RAM, Windows reserves a 32 MiB device buffer per card to stage eligible Glimmer matrices during encoding. Use VRAM when the whole tower fits. Thanks to [mat82429](https://github.com/adamczhang/Brilliance/issues/62) for reporting the stalls and comparing both placements.

Both layouts passed Chat Completions, Responses and Messages, including streaming and tool round trips. They also passed reasoning, an image and both video colour orders. Audio input returns HTTP 501 because this file has no audio encoder.

These measurements predate the 32 MiB staging buffer. One-card KV capacity can now be slightly lower. Measured on Radeon AI PRO R9700 cards at −15% board power, −50 mV, −400 MHz core offset and 2700 MHz VRAM. The recommended table uses median decode after 5,000 input tokens. BetterBench 0.6.1 uses a mix of eight categories. Its eight-user figure combines all streams.

| Cards | 5,000-token decode (tok/s) | BetterBench decode (tok/s) | Eight users (tok/s) | Shared KV tokens | Peak VRAM per card |
|---|---:|---:|---:|---:|---:|
| 1 | 71.92 | 95.59 | 235.26 | 1,284,832 | 31.09 GiB |
| 2 | 118.64 | 153.89 | 322.31 | 2,358,128 | 31.01 GiB |

### Muse Glimmer 1.5 30B KTQ-v1 m500 and h650, keptn's

`keptn/muse-glimmer-1.5-30b-ktq` (revision `57cac21`), Apache 2.0 and Meta's usage policy: `muse-glimmer-1.5-30b-ktq-v1-m500-tp1.rad` (25.19 GiB) for one card and `muse-glimmer-1.5-30b-ktq-v1-h650-tp2.rad` (30.82 GiB) for two. keptn's KTQ-v1 (EXL3-V3) conversions of Meta's Muse Glimmer 1.5 30B; each file keeps the BF16 vision and video tower, the DFlash2 assistant and a chat template. They need the bundled radiance-ktq plugins, r0.7.0 or newer (`museglimmer_ktq`, `libr4d_museglimmer`, `ktqi`), which ship in the package. keptn's card scores h650 at 0.0010 mean KLD against BF16 on wikitext-2 (IQ8R 0.0009) and m500 at 0.0047.

**Preview** on 1 and 2 cards. For the current recommendation see [M595](#muse-glimmer-15-30b-ktquant-v22-m595). Profiles: `muse-glimmer-1.5-30b-ktq-1card`, `muse-glimmer-1.5-30b-ktq-2card`. The one-card profile serves m500: int8 KV, the vision tower in host memory, eight sessions up to 1,048,576 tokens each, 2,048-token batches, DFlash2 drafting. The two-card profile serves h650: BF16 KV, the vision tower on the cards, host-memory exchange between the cards (`p2p: off`), the same limits otherwise. These follow keptn's example configurations. Checked on R9700s (2026-12-19, -20% / -20 mV / 2518 MHz; m500 on one card, h650 on two): Chat Completions, Responses and Messages, whole and streamed; typed tool calls and round trips on all three APIs; a picture; video, both colour orders; audio refused with 501; a system role; thinking at `high` and `low`; eight requests at once; a clean stop. m500: peak 31.05 GiB on the card, 9.76 GiB of int8 KV (about 1.5 full-length sessions), 11.64 GiB of pinned host memory (the 2.50 GiB token embedding, the 3.24 GiB vision tower and checkpoints), ready in 9.3 s, 44% of drafted tokens accepted on the check prompts. h650: peak 30.99 GiB per card, 13.01 GiB of BF16 KV a card (about 2.0 full-length sessions), 10.23 GiB of pinned host memory, ready in 10.3 s, 33% of drafted tokens accepted. Speed card (2026-12-19, -20% / -20 mV / 2518 MHz, thinking at the profiles' default, `ktqi` and `libr4d_museglimmer` loaded; m500 on bus 3, h650 on buses 3 and 9): m500 79.0 tok/s for one request, 142.2 total at 2, 192.1 at 4 and 222.1 at 8 (29.1 a stream), 18% of drafted tokens accepted on its story prompts; h650 82.1 for one request, 135.6 at 2, 177.5 at 4 and 195.2 at 8 (26.2 a stream), 12% accepted. On these prompts both are slower than the IQ8R profile (110.3, 360.2 at 8) and, past one request, the U5 profile (72.3, 300.7 at 8); keptn's files remain available.

The model reasons before it answers, and its chat template has no switch for it. The profiles set `reasoning-effort: high`, so a request that names no effort reasons at `high`; `reasoning_effort: low` gives shorter reasoning, and `max` maps to `xhigh`, the template's own default. A request that asks for no thinking (`enable_thinking: false` at the top level or in `chat_template_kwargs`, `reasoning_effort: none` or `minimal`, Responses `reasoning.effort: none`, Messages `thinking.type: disabled`) gets the template's lowest level, `low`, and a thinking budget of 0, so the answer follows at once. A budget the request names itself (`thinking_token_budget`) is kept. With tools in the request, an off word lowers the reasoning to the lowest level and does not remove it: closing the reasoning at once opens the reply to the user, and the tool call is lost. `thinking_token_budget: 0` still forces it, so do not send it with tools. In v2026.12.20 the off words got the highest level ([#50](https://github.com/adamczhang/Brilliance/issues/50)). Measured on h650 (2026-12-21, two R9700s, buses 3 and 9, -20% / -20 mV / 2518 MHz, greedy): a one-word question took 11 output tokens with any off word and 215 at the default. With tools, an off word kept all three expected tool requests (one of them two parallel calls) at 44 to 45 reasoning tokens against 91 to 297 at the default; with a budget of 0 as well, all three were answered in text with no call. Answers without reasoning are drafted less well: over three 120-word stories 7% of drafted tokens were accepted against 39% with reasoning, about 60 tok/s against 195, though each story was ready sooner. m500, h700 and U5 have the same levels and were not run with this change. Give a request that reasons a few thousand tokens of `max_tokens`.

**Preview** on two cards. Profile: `muse-glimmer-1.5-30b-ktq-2card-m555`

M555 and H650 are also available. On two R9700s (core −400 MHz, board power −25%, −25 mV, VRAM 2518 MHz), eight sequential stories averaged 106.8 tok/s on M555 and 98.6 on H650. Median time to the first token was 142 ms and 157 ms respectively. Both passed image, video order, tool and reasoning checks. These are different quantizations. Keep H650 if you prefer its answers. The M555 file is 25.58 GiB. Eight slots share 2,446,656 tokens of cache in the measured setup, with a limit of 1,048,576 per request.

**Preview** on two cards. Profile: `muse-glimmer-1.5-30b-ktq-2card-h700`

**keptn's h700 file** (`muse-glimmer-1.5-30b-ktq-v1-h700-tp2.rad`, 32.28 GiB, revision `bf2c21e`, which keptn calls his most accurate file for two 32 GB cards) uses the same two-card settings as h650. It needs radiance-ktq r0.7.1 or newer (the package ships r0.7.4). Checked on two R9700s (2026-12-20, buses 3 and 9, -20% / -20 mV / 2518 MHz, radiance-ktq r0.7.2): the release kit's text, tools, thinking, picture and video checks, a system role, thinking at `high`, `low` and `xhigh`, DFlash2 drafting and a clean stop; peak 30.98 GiB per card, the KV cache filling the profile's budget as with h650. Host-memory exchange between the cards resolves to `libr4d_museglimmer`'s host-mailbox all-reduce kernels. No speed card yet.

Not run on 4 cards.

### Muse Glimmer 1.5 30B IQ8R with its DFlash2 drafter

`Danielkgr/Muse-Glimmer-1.5-30B-IQ8R-Radiance`, `Muse-Glimmer-1.5-30B-IQ8R.rad`, 34.04 GiB; Apache 2.0 and Meta's usage policy. A community conversion of Meta's Muse Glimmer 1.5 30B with its DFlash2 assistant and BF16 vision tower in one file. The repository was `Danielkgr/Muse-Glimmer-1.5-30B-Radiance` until 2026-12-20; a copy fetched under that name is found and used where it is, with no new download.

**Preview** on 2 cards: 262,144 tokens x 8, int8 KV, up to 15 drafted tokens, 2,048-token batches, as the conversion was tested. Profile: `muse-glimmer-1.5-30b-2card`. Checked on two R9700s (2026-12-18): Chat Completions, Responses and Messages, whole and streamed; typed tool calls and round trips; a picture; a red-then-blue video; thinking; eight requests at once. Peak 26.3 GiB per card, a clean stop. Speed card (2026-12-18, buses 3 and 9, -20% / -20 mV / 2518 MHz, thinking at the profile's default): 110.3 tok/s for one request; 204.0 total at 2, 300.7 at 4 and 360.2 at 8 (52.4 a stream); 18% of drafted tokens accepted on its story prompts.

The model thinks before it answers unless the request sends `chat_template_kwargs: {enable_thinking: false}` and no tools. The profile sets `reasoning-effort: high`, so a request that names no effort thinks at `high`; the template's own default, `xhigh`, is still there for a request that asks for it (`xhigh` or `max`). Give a thinking request a few thousand tokens of `max_tokens`. The file has no Muse 1.5 spatial video pooling, so video is sampled as for Muse Glimmer 30B.

Not run on 1 or 4 cards. Supported, but no longer recommended: keptn's KTQ-v1 files take its place.

### Muse Glimmer 1.5 30B U5 with its DFlash2 drafter

`Tangenius/Muse-Glimmer-1.5-30B-U5-DFlash2-Radiance`, `muse15-u5.rad`, 25.73 GiB; Apache 2.0 and Meta's usage policy. A community conversion of Meta's Muse Glimmer 1.5 30B: a 5-bit trunk (128-weight groups), an int8 head, the DFlash2 drafter and the BF16 vision tower in one file. The profile uses the template inside the file, which is Meta's; its `is not sameas false` test compiles since Radiance PR #1433. The repository's `muse15.jinja` (the same template with that test written `is sameas(false)`, which earlier profiles used) still works as an `override-chat-template`. `-Fetch` downloads the file.

**Preview** on 1 card: 262,144 tokens x 16 sharing 767,104 tokens of int8 KV (with a 4 GiB host tier), 4,096-token batches, 7 drafted tokens with an adaptive window, as the uploader set it. Profile: `muse-glimmer-1.5-30b-u5-1card`. Checked on one R9700 (bus 3, 2026-12-19, -20% / -20 mV / 2518 MHz): Chat Completions, Responses and Messages, whole and streamed; typed tool calls and round trips on all three APIs; a picture; thinking at the default and at `xhigh`; four requests at once. Weights take 23.41 GiB of VRAM and the token embedding 2.50 GiB of pinned host memory; the card peaked at 31.0 GiB and Available host RAM fell about 9.3 GiB at start. 58% of drafted tokens were accepted on the check prompts. Speed card on the same card (2026-12-19, 256 greedy tokens of the card's story prompt, one pass per level): 72.3 tok/s for one request and 300.7 total at 8 with the shipped 7 drafts; 74.6 and 303.6 with 15 drafts, a tie within one pass's noise. The uploader reports 93.9 tok/s for one request and 318.6 total at 16 with 15 drafts from a text-only setup and other prompts, and 7 drafts 11-22% faster at 20K-60K-token prompts, which the speed card does not test.

The model reasons first, and Meta's template has no switch for it. The profile sets `reasoning-effort: high`; `reasoning_effort: low` gives shorter reasoning, and `max` maps to `xhigh`, the template's own default. A request that asks for no thinking (`enable_thinking: false` at the top level or in `chat_template_kwargs`, `reasoning_effort: none` or `minimal`, Responses `reasoning.effort: none`, Messages `thinking.type: disabled`) gets the template's lowest level, `low`, and a thinking budget of 0, so the answer follows at once. A budget the request names itself (`thinking_token_budget`) is kept. With tools in the request, an off word lowers the reasoning to the lowest level and does not remove it: closing the reasoning at once opens the reply to the user, and the tool call is lost. `thinking_token_budget: 0` still forces it, so do not send it with tools. In v2026.12.20 the off words got the highest level ([#50](https://github.com/adamczhang/Brilliance/issues/50)). Give a thinking request a few thousand tokens of `max_tokens`. Setting `mm-max-patches: 0` in a copy of the profile would give the vision tower's 3.24 GiB to the KV cache for text-only use.

Not run on 2 or 4 cards. Pictures in, not video (not checked). For one card we recommend [M595](#muse-glimmer-15-30b-ktquant-v22-m595).

### FLUX.3 [klein] IQ8R

`StillDeadcode/radiance-flux-3-klein-iq8r`, `flux-3-klein-iq8r.rad`, 9.35 GiB; gated, FLUX Kommunity License.

**Preview** on 1 card: `/v1/images/generations` and `/v1/images/edits`, 16 unguided steps, to 2048x2048. New in 0.4.0. Profile: `flux3-klein-1card`

### Krea 2 Turbo IQ8R

`StillDeadcode/krea-2-turbo-radiance-iq8r`, `krea-2-turbo-iq8r.rad`, 16.37 GiB; gated, Krea 2 Community License.

**Preview** on 1 card: `/v1/images/generations`, 8 unguided steps, to 2048x2048; edits answer 501. New in 0.4.0. Profile: `krea2-turbo-1card`

Not run on 2 cards.

### Four-card measurements with extra VRAM reserved

Source variants on the test machine reserve about 1 GiB of VRAM on the fourth card, or on every card
when using one process per card. The fourth card peaked at 29.69–29.98 GiB with extra headroom, compared
with 30.70–30.98 GiB for the measured defaults. The variants move experts to host memory, shrink the
KV cache, or both, depending on the model. Qwen3.8-Flash-Next produced identical greedy text with the
extra reserve and peaked at 29.91 GiB compared with 30.92 GiB. GLM-5.3-Flash with one process per card
also produced identical greedy text and peaked at 29.94 GiB compared with 30.94 GiB. The one-process
GLM profile peaked at 29.96 GiB compared with 30.96 GiB and repeated greedy answers with the reserve.
Hy4-flash m410 peaked at 29.96 GiB with the reserve.

### DeepSeek-V4.1-Flash-1214, IQR-V4 u2fast

Use `Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD`, `deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad` (251.94 GiB) and `deepseek41-1214-minja.jinja` from revision `cd73f9f5c06d1c2306aa2d1e39595fd897af76db`.
**Runs** on two or four cards with one process per card. Profiles: `deepseek41-2card`, `deepseek41-4card-heat36`, `deepseek41-4card-wave4`.

**Not run** on 1214 in a single process. Profile: `deepseek41-2card-oneproc`.

For single chat on four 32 GiB RDNA4 cards, we recommend
`deepseek41-4card-pearcenator-v2`. Use the [V2 model and matching
template](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-IQR-V4-1.83bpw-RAD/tree/50f2f4ff3e0e54f6613e276d434c31243bd34371).
V2 uses mixed-rate experts including one-bit weights. Keep the V1 file if you
prefer its answers. Both processed still images, called tools and passed the
eight short answer checks on four R9700s (−25% power,
−25 mV, −400 MHz core, 2518 MHz VRAM). With the same 32K settings, V2 decoded
at 22.91 tok/s against 18.47 for V1 on the speed card, and 28.60 against 22.87
on held-out prompts. These runs do not establish quality parity.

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
A whole-number reasoning effort from 1 to 100 is accepted from the build after 2026.12.22: send `"chat_template_kwargs": {"reasoning_effort": 40}`.
The recommended two-card profile uses BF16 KV with drafting off.

**TP4 speed tests.** On four R9700s at −20% power, −20 mV, 2518 MHz and 1,536 MiB
headroom, the hotfix development build ran three 256-token greedy story prompts per
setting after warmup. Rates count decode time after the first token. The timed
streams spent their output budget on reasoning. These are decode rates, not
time to a finished story. The table below records the earlier pool comparison.
See the [current speed card](#recommended-quant-one-per-model-family) for both card counts.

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

For example, run `.\serve.ps1 -Profile deepseek41-4card-wave4` from the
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

**Computer Use** is an independent Desktop Agent extension. It requires a
separate DeepSeek Harness installation, a compatible model and interactive
approval. See [connection and privacy guidance](../docs/DEEPSEEK-COMPUTER-USE.md).
Windows uses checked host exchange in place of Linux chained launches.

All packaged 1214 profiles specify exact reductions, a 32,768-token context, a 512-token batch and a drive tier for experts that do not fit in memory. The 1017 measurements do not apply.

For TP2 on a host with at least 104 GiB **available before launch**, try setting
`expert-ram-mib: 38912` in a copy of the profile. On the test machine this raised
single-request speed from 5.4 to 7.5 tok/s. Both ranks together used a larger ordinary
RAM store, leaving 22.94 GiB available at the low point. The 40 GiB pinned pool stayed
unchanged. Keep the default 24 GiB store on machines with less available RAM.
A 48 GiB store exceeded the combined startup budget on the same 128 GiB host.

### Hy4-flash IQR-V4 u3

`keptn/hy4-flash-iqr`, `hy4-flash-iqr-v4-u3.rad`, 128.61 GiB; trellis u3 and w4nl64 routed experts, a u5 trellis trunk, 60.24 GiB of E4M3 Engram tables, the IQ8R DFly2 drafter; Tencent Hy License 1.0.

**Preview** on 2 cards: text and tools; 8K x 1, bf16 KV, no drafting, the exact wire. Since 0.4.2 each card keeps the decode-hot experts first, by keptn's routing profile (`expert-profile: hy4-expert-profile.json`, as `hy4-2card-m300`): checked 2026-12-07 against 0.4.1's profile on the 0.4.1 package, greedy text identical (8 of 8), the same 25.54 GiB of experts a card; the decode gain is not measured yet. Experts that do not fit a card sit in a 17,408 MiB pinned pool (25.5 GiB of experts on each card and 3.8 GiB in the pool on the test machine); the Engram tables are read from the file. Loads in about 16 s from a warm file cache, 30.5 GiB of each card. Smoke checks pass; greedy text agrees with four cards except at near-ties. Decode about 48 tok/s. With the DFly2 drafter (32K x 2, coupled, adaptive depth): greedy text with and without it agrees except at near-ties, a benchmark decodes 52 tok/s combined against 47 without it, faster on JSON and summaries and slower on prose (43 against 48) and reasoning, because the verify reads more of the pooled experts. Not soaked; stop under load unchecked. Profiles: `hy4-2card` (`hy4-2card-dfly`, the DFly2 profile measured here, was removed in 0.4.1: `hy4-2card-m300` is the two-card drafting profile)

**Preview** on 4 cards: text and tools; 64K x 8, bf16 KV, the DFly2 block drafter (five positions, coupled, adaptive depth, SuffixDecoding), every expert on the cards, the exact wire. Loads in about 18 s from a warm file cache, 28.6 GiB of each card. Smoke checks pass; greedy text with and without the drafter agrees except at near-ties; three needles found at 16K and 56K. Since 0.3.3 the profile turns on the pipelined prefill (`RADIANCE_HY4_JUNCTION`, `RADIANCE_HY4_PIPE`, `RADIANCE_HY4_PIPE_ATTN`; each 4,096-row chunk in two 2,048-row pieces): A benchmark measured 4,492 tok/s prefill at 32K against 3,380 in 0.3.2 (+33%; +32-33% from 16K to 64K), the pipe together with 0.3.3's four-card reduction fix, and no slower decode; greedy text can differ from the unpiped run at near-ties, and every planted fact in the long-context checks stayed right. Not soaked; stop under load unchecked. Measured with `hy4-4card-dfly`, removed in 0.4.1 as a copy of `hy4-4card-dfly-u4` with the u3 file: serve u3 on four cards with that profile and `-Model`

Not run on 1 card.

### Hy4-flash IQR-V4 u4

`keptn/hy4-flash-iqr`, `hy4-flash-iqr-v4-np.rad`, 140.11 GiB; trellis u4 and w4nl64 routed experts, the model card's lowest-KL file; otherwise as u3.

**Preview** on 2 cards: text and tools; `hy4-2card`'s settings with a 21,504 MiB pinned pool (u3's 17,408 MiB is refused at plan time: u4's experts are about 11.5 GiB larger). 9.5 GiB of experts a rank in the pool, 30.5 GiB of each card; loads in about 18 s from a warm file cache. Smoke and API checks pass (chat, Responses, Messages, streaming, tools); greedy text agrees with four cards except at near-ties. A benchmark: 28.7 tok/s combined decode (one sequence; 28 to 29 in every category), against 47.3 for u3's `hy4-2card` with the same decode settings, so `hy4-2card` is the faster profile on two cards, because u4's larger experts put about 9.5 GiB a card in the pinned pool, read over PCIe at every step; one request at a time, so four take turns (about 28 tok/s in all). Prefill about 795 tok/s at a 1K prompt and 1,320-1,450 at 2K-6K. Not soaked; stop under load unchecked. Measured with `hy4-2card-u4`, removed in 0.4.1 (u3's `hy4-2card` is faster on two cards)

**Preview** on four cards. The U4 profile accepts text, tools, pictures and video. The test machine pinned 890 MiB per rank for the vision tower. It read the 60.24 GiB n-gram table into the file cache in 13.1 seconds and began serving after 39.5 seconds. The warm-up is skipped if available RAM cannot cover the table and a 6 GiB reserve. Earlier results with text only follow (64K x 8, the DFly2 drafter, every expert on the cards). Loads in about 20 s from a warm file cache, 30.1 GiB of each card. Smoke and API checks pass. A benchmark: about 157 tok/s combined decode (126 on prose to 185 on summaries), the same as u3's `hy4-4card-dfly`; about 339 tok/s in all with four requests (u3: 360); prefill about 2,680 tok/s at a 1K prompt and 3,180-3,200 at 2K-6K. Since 0.3.3 the profile turns on the pipelined prefill, as `hy4-4card-dfly`: 4,551 tok/s prefill at 32K against 3,390 in 0.3.2 (+34%; +33-37% from 16K to 64K), with no slower decode; greedy text can differ at near-ties, planted facts stayed right. Not soaked; stop under load unchecked. Profile: `hy4-4card-dfly-u4`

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

Run `.\serve.ps1 hy41-iqr-4card -Fetch` for [Pearcenator's 4.66 bpw GPTQ conversion](https://huggingface.co/Pearcenator/Hy4.1-flash-IQR-V4-4.66bpw-RAD/tree/3a006e789ba65bf03668cd455ec4e477ed02da71).
V2 uses the same filename as V1. Before you omit `-Fetch`, verify the file
with `Get-FileHash`. The 153.51 GiB V2 file has SHA-256
`b8ebcbfe3d47ad499c1ecef85afc82fa1b91dd325a7987030508d4e677a98338`.
Use a build with support for the rotated INT8 output layer. The built-in
Hy4 plugin uses the DFly2.1 drafter in the same file.

The profile admits up to 16 active requests with a 64K limit per request.
They share the I8 KV cache. Check the startup report for how many full
contexts fit. A four-card test with 32 GiB R9700s and extra display
headroom backed about six full contexts. Shorter prompts can run together
in all 16 slots. The 4,096-token prefill batch runs in two pieces when
eligible. FP8 index scoring and split prefill can change token choices.
Use `-Env RADIANCE_HY4_INDEXER=exact,RADIANCE_HY4_PIPE=0` to disable both.

All routed experts stay in VRAM. The vision tower runs from system RAM
for pictures and video. The 60.24 GiB
of FP8 Engram tables stay file-backed. At startup Brilliance reads them
into the Windows file cache when enough RAM is free. Windows can reclaim
those pages under pressure. Keep the model on a fast local SSD.

### Hy4.1 Flash INT4 with DFly2.1

The [dad-vibes INT4 conversion](https://huggingface.co/dad-vibes/Hy4.1-Flash-INT4-W4A8-FP8-rad-DFLY2/tree/33ce285c5efb83f2dd819afb6ad4d589d76ae9ff) remains available for four cards.
Run `.\serve.ps1 hy41-4card -Fetch` to download and verify the 21 parts.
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
- `hy41-ktq-4card` holds all experts in VRAM. The plan fits eight full
  sessions. Tests used short concurrent requests and separate 5K inputs.

Both use INT8 KV, exact transfers and up to four draft tokens. Adaptive
verification can change greedy answers. Use `-Ppc` to run one process per
card if needed. The INT4 conversion without draft weights cannot use this preset.

### Hy4-flash EXL3-V3 m300 and m410

`keptn/hy4-flash-exl3`, `hy4-flash-exl3-v3-m300.rad` 120.89 GiB and `hy4-flash-exl3-v3-m410.rad` 139.88 GiB, revision 39c05295; EXL3-V3 `mad` trellis routed experts at 3.00 and 4.10 bits a weight, the IQR files' trunk, Engram tables and DFly2 drafter; served by the ktqi kernels from keptn42's radiance-ktq; Tencent Hy License 1.0; new in 0.4.1.

**Preview** on 2 cards with M300. For the fastest measured decode choose `hy4-2card-m300-batch2048`. The current M300 profiles support text, tools, pictures and video. The legacy profile accepts text only. The current profiles use 32K x 2, bf16 KV, the DFly2 drafter and a 17,408 MiB pinned pool with the hottest experts on the cards by keptn's expert profile (22.5 GiB of experts on each card, 3.7 GiB in the pool, each card peaking at 30.98 GiB). Before table warming, loaded in about 20 s from a warm file cache; repeated greedy requests give the same text; drafting changes greedy text, and `BRILLIANCE_EXACT_VERIFY=1` does not make it match drafting off on two cards (known issue 5). One stream: decode 89.6 tok/s against 58.3 for u3 with the same settings, 65.3 against 57.0 without the drafter; prefill 3,033 at 2K and 2,817 at 8K. Slightly lossier than u3 (keptn's model card: mean KL 0.0239 against 0.0178). Not soaked. Profiles: `hy4-2card-m300`, `hy4-2card-m300-verify3`

**Preview** on two cards with a smaller 2,048-token prefill batch. Profiles: `hy4-2card-m300-batch2048`, `hy4-2card-m300-batch2048-verify3`

**Preview** on 4 cards, m410, recommended: text, tools, pictures and video; `hy4-4card-dfly-u4`'s settings (64K x 8, the DFly2 drafter, every expert on the cards, 17.94 GiB of experts a card). Before table warming, loaded in about 27 s from a warm file cache; repeated greedy requests give the same text; drafting changes greedy text, and `BRILLIANCE_EXACT_VERIFY=1` makes it match drafting off (known issue 5, checked again 2026-12-13). One stream (with extra VRAM reserved): decode 131.1 tok/s against 139.4 for u4, prefill 2,823 at 2K and 3,344 at 8K (u4: 2,777 at 8K). Mean KL 0.0073 (keptn's model card). Not soaked. Profile: `hy4-4card-m410`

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
per-request opt-in. Project and Add use `"control_vector": true`; the prefix cache keeps steered and
unsteered requests separate. Loading a vector selects serial prefill, including on the four-card
profile. Hy4 rejects live slots, CAST and token gates. See the [configuration example](https://github.com/adamczhang/Brilliance/blob/v0.4.3/docs/GUIDE.md#hy4-flash-control-vectors-on-windows).

**Experimental**, any Hy4-flash file: `kv-cache-dtype: i8` (new in 0.4.2, ported from RadianceHy4Flash) stores the sparse layers' latent cache as a rotated int8 row, 656 bytes a token and layer against 1,152 at bf16 (43% less; the sliding, indexer and n-gram caches stay as they are). It is opt-in: no shipped profile sets it, and every bf16 profile gives byte-identical output to 0.4.1 (m300 on 2 cards, 18 of 18 golden answers, token ids and logprobs). Its cost was measured on m300, 2 cards, against the same file with bf16 KV over 26,459 positions of 12 documents: mean KL 0.054 (median 0.003), top-1 agreement 94.0%, perplexity +0.75%; per-document means 0.007 to 0.137. Answers stay fluent but differ from bf16 KV after a few dozen tokens, and repeated requests are identical. This misses the bar the upstream design set for an opt-in (mean KL at most 0.01, top-1 at least 97%), so it stays experimental.

Not run on 1 card.

### ERNIE-5.5-Flash-Preview, IQ8R trunk + DSpark

`gostar77/ernie-5.5-flash-iq8r-dspark-radiance`, `ernie55-iq8r-dspark.rad`, 154.62 GiB; Baidu's MXFP4 routed experts byte for byte, an IQ8R trunk, the bundled DSpark drafter; Apache-2.0.

**Preview** on four cards (TP4; every rank runs attention and holds 128 of each layer's 512 experts): text and tools; 16K x 1, bf16 KV, drafting off, the exact wire. The container does not fit four cards: each card holds about 19 GiB of experts (about 30.7 GiB of each card in all), and the rest sit in an 18 GiB pinned pool (3.2 GiB a rank of experts) and 44.95 GiB of ordinary RAM (`expert-ram-mib`, 11.24 GiB a rank); none is read from the file while serving. Available host memory fell from about 110 GiB to about 42 GiB while it served; the start refuses if its peak would leave less than 6 GiB. Loads in about 32 s from a warm file cache. Chat (thinking on and off), raw completions, a tool call and streaming pass; greedy text repeats exactly. Each rank keeps its decode-hot experts on the card: `expert-profile: ernie55-expert-profile.json`, the decode routing counts of 40 held-out chat, code, maths, Chinese and tool prompts (12,108 decode tokens) recorded with `expert-stats`, shipped beside the profile. Placement only: on 8 other greedy prompts the tokens and log-probabilities are bit-identical to index-order placement. Indications from the server's timings, not benchmarks: about 18.6 tok/s decode on those 8 prompts (9.5 in index order), about 460-470 tok/s prefill at 2K, 8K and 16K. With `prefill-stage: on` (the shipped setting): prefill about 753 tok/s at 2K and 761 at 8K against 464 and 468 without it on the same boot, decode about the same (18.45-18.53 against 18.31-18.63), greedy text and log-probabilities bit-identical; a prompt step of more than 1,024 tokens copies each layer's pooled experts to the card ahead of the layer (a 679 MiB ring a card), and the pool holds 697 experts a rank (518 without), so none reaches the drive. Three cards (upstream's `expert-split: 204,204,104`, the third rank experts-only) loaded too, but its start warned: about 7.3 GiB of experts a rank were read from the drive (the RAM store is split evenly, and the 24 GiB floor of the time capped it), and the experts-only rank keeps no KV, so the prefix cache's host tiers were off; it decoded at about 6-7 tok/s. The bundled DSpark drafter stays off: its own experts (about 8 GiB) would not fit off the drive within the floor. Two cards have no profile: one process at two cards is refused at plan (about 80 GiB of pools against the 47.8 GiB it may pin), and one process a card was admitted at plan only with about 11.4 GiB of experts a rank read from the drive, not run. Not soaked; stop under load unchecked. With DSpark on (a measurement variant, removed in 0.4.1): byte-identical to drafting off once shard-trunk and shard-attn are pinned on (left on auto they followed the drafter and the text differed), 24.4 tok/s against 28.9; it needs a 16 GiB RAM store a rank and about 99 GiB available. Profile: `ernie55-4card`

### ERNIE-5.5-Flash-Preview, IQ3R-S experts + DSpark

`gostar77/ernie-5.5-flash-iq8r-dspark-radiance` revision c5ed006b, `ernie55-iq3rs-iq8r-h8-dspark-experimental.rad`, 120.12 GiB; IQ3R-S routed experts marked experimental by its author, the IQ8R trunk, the bundled DSpark drafter; Apache-2.0.

**Preview** on four cards (TP4). Profiles: `ernie55-4card-iq3rs-ppc-dspark`, `ernie55-4card-iq3rs-dspark`.

Both profiles now move experts according to use. On three uncached 5,000-token
prompts, median decode rose from 81.98 to 107.20 tok/s with one process per card
and from 68.53 to 96.37 tok/s with one process. The first requests reached 92.21
and 78.29 tok/s respectively. Placement can change wording. Set `deterministic: true`
to keep experts in fixed locations. The older speed cards below use different prompts.
Text and tools, one request at a time, bf16 KV and the exact wire.
The recommended `ernie55-4card-iq3rs-ppc-dspark` runs one process per card and now serves 32K
instead of 16K. The extra KV cache takes about 125 MiB per card from the experts' share. It pins
about 33.5 GiB of host RAM. `ernie55-4card-iq3rs-dspark` runs in one process and keeps a 16K context.

The recommended profile splits each routed expert by width across four ranks. Each rank reads about
62.7 GiB at startup because it needs the whole `down` matrix. For a shorter start at the cost of
slower decoding, set `expert-split: 128,128,128,128` in a copy of the profile to assign whole experts
instead. IQ3R-S is lossier than the MXFP4 container. See [At a glance](#at-a-glance) for the trade-off.

### ERNIE-5.5-Flash-Preview, eniga's IQR-V4

`eniga/ernie-5.5-flash-iqr-v4` revision 4bc4c697, `ernie55-iqr-v4-u3.rad`, 127.0 GiB; IQR-V4 3-bit routed experts, Baidu's block-FP8 trunk, the bundled DSpark drafter; Apache-2.0.

The container has no chat template. `ernie55-2card-iqr` requires `ernie55-chat-template.jinja` from the same eniga revision. Use `-Fetch` or place the template beside the `.rad` file.

**Preview** on two cards (TP2, one process): text and tools; 131K x 4, int8 KV, DSpark seven deep on an adaptive window, the exact wire. Each card holds about 17.9 GiB of routed experts; the rest sit in a 40 GiB pinned pool (one process at two cards may pin about 47.8 GiB, so eniga's 84 GiB pool cannot be pinned) and an 18 GiB RAM store a rank, and about 1.45 GiB a rank is read from the container on disk. Loaded in about 33 s (buses 3 and 9); each card peaked at about 30.7 GiB; Available fell from about 105 to about 20 GiB. All 20 test prompts (chat, code, GSM8K-style, a tool call, French, Chinese) answered; against the MXFP4 container greedy text matched on 3, every checkable answer was correct and the tool call identical. Drafted greedy text differs from `-Draft off`, also with `BRILLIANCE_EXACT_VERIFY=1`, and the first few answers of a load can vary while the adaptive window settles (known issue 5); `deterministic: true` does not change that. Not soaked. Speed: the speed card. Profile: `ernie55-2card-iqr`

### ERNIE-5.5-Flash-Preview, Changlang1's u21

`Changlang1/ernie55-u21` revision 458a41567d, `ernie55-u21.rad`, 121.44 GiB; mixed-rate routed experts (21% of their weights GPTQ u4, the rest u3, two rates inside a layer), the router and output head IQR8, the attention compression projection bf16, the rest of the trunk i8, the bundled DSpark drafter; the original ERNIE-5.5 licence. Its author reports a KL divergence of 0.067 and 93.57% top-1 agreement against the original model. Neither the container nor the repository carries a chat template, and Baidu defines the format in Python (`encoding_ernie.py`) with no Jinja file: the profiles use eniga's `ernie55-chat-template.jinja` (`-Fetch` gets it), byte-identical to Radiance's own ERNIE template, which renders the same text as Baidu's encoder on ten test conversations (system, thinking on, off and low, tools, tool calls and results, history with reasoning, Chinese) when the tool JSON keeps the caller's key order.

**Preview** on two cards (TP2, one process), new in 0.4.6: text and tools; 199,936 x 1, bf16 KV, DSpark seven deep on an adaptive window, the exact wire, 8,192-token prefill steps over two chunks (`prefill-span: 2`), RadianceErnie55's two-card settings fitted to Windows. A 40 GiB pinned pool and a 36 GiB RAM store hold the experts that do not fit on the cards; the embedding table is in RAM. Checked on 2026-12-12 with its shipped settings (the pipelined prefill off): loaded in about 34 s; each card peaked at about 31.0 GiB. Arithmetic, a word problem, Chinese, a tool call and a lookup in a 9,240-token document answered correctly; DSpark accepted 23 of 49 drafted tokens. Not soaked. The context limit now ends at the last complete HCA cache block. Historical speed card (2026-12-12): 7.2 tok/s for one request, 8.7 in all at two (†); DSpark accepted about 20% of its drafts on the story prompts, against 43% for `ernie55-2card-iqr`. No four-card profile ships for this container: both starts of one on the test machine stopped inside the HIP runtime after loading the weights ([Known issues](#known-issues)). Profiles: `ernie55-u21-2card`, `ernie55-u21-2card-verify3`

### ERNIE-5.5: the RadianceErnie55 port

Since 0.4.6 the ERNIE-5.5 engine carries the work of Code000-211's [RadianceErnie55](https://github.com/Code000-211/RadianceErnie55) fork (commit 872fcbaf) and Pearcenator's pull requests #8, #10, #11 and the DSpark part of #13: fused HCA and DSA kernels, WMMA prefill forms, a 512-thread direct-bf16 router, the int8 HCA window cache, the coupled DSpark walk (`dspark_walk_topk`), the two-piece pipelined prefill (an opt-in here), the per-layer scratch arena, and `--draft-expert-placement vram`. Other models' kernels are unchanged: where a shared kernel gained a faster form, Brilliance kept the old one or put the new one behind an opt-in. The switches, all read once at startup ([Settings reference](https://github.com/adamczhang/Brilliance/blob/main/REFERENCE.md), "ERNIE-5.5 switches"):

| Switch | Default | What it does |
|---|---|---|
| `RADIANCE_ERNIE_PIPE` | off (opt-in; on at two and four cards in RadianceErnie55) | `1` splits each prefill step over two pieces so one card's experts run while the other's attention does. On the test machine (u21 container, two cards, 2026-12-12) its greedy output was bit-identical to the unpiped path on prompts of 996 to 5,576 tokens and answered every lookup correctly, but on a 9,240-token prompt the first token's log-probability differed by 7.5e-6 and the reply left the unpiped one at its 29th token (both answers correct). It stays an opt-in until it matches token for token |
| `RADIANCE_ERNIE_DSA_ONLY_I8` | off (opt-in, PR #10) | With `kv-cache-dtype: i8`, keeps the HCA window and the drafter's window in bf16 and only the DSA latent cache at int8 |
| `RADIANCE_ERNIE_PART_BF16` | off (opt-in, PR #11) | Exchanges the attention partials in bf16 on the exact wire; changes the bits |
| `RADIANCE_MLA_PROJECT_WMMA` | off (opt-in, Brilliance) | The fork's WMMA prefill form of `mla_project` (16 rows and up), in ERNIE's kernel library only. It sums in another order, so it changes bits and is not batch-invariant. Off, ERNIE keeps the row kernels; other models never load that library |
| `--draft-expert-placement vram` | `auto` | Keeps every drafter expert resident on the cards (a VRAM floor a rank). `auto` and `host` are unchanged |

A fix of Brilliance's own: with the fork's per-layer scratch arena (`RADIANCE_ERNIE_ARENA_PACK`, on), a prefill step taller than the routed-expert pass (1,024 rows unless `prefill-span` raises it) runs the pass once per chunk, and the later passes read the layer's quantised input after its space had been handed to two later buffers. Unpiped, every prompt longer than about 1,000 tokens answered from corrupted activations (wrong lookups in a long document; short prompts and the fork's piped default, whose pieces are 1,024 rows, were unaffected). Brilliance keeps that input live to the layer's last operation; a host test plans the step at one, two and four cards, piped and not, with and without `prefill-span`, for IQR and MXFP4 experts and at 1,023 to 8,192 rows, and finds no overlap. The fork's code has the same fault wherever its prefill is not piped (one card, or a step cut at a checkpoint).

ERNIE-5.5's card kernels are RadianceErnie55's own kernel library, `libr4d_ernie55`, kept apart as the fork keeps it (in Brilliance's source, `plugin/ernie55`). The package carries it in a plugin home of its own, `share\radiance-ernie55`, and `serve.ps1` puts that home first when a profile names `libr4d_ernie55` or the model patch selection resolves to `ernie55`. `libr4d` is unchanged and still serves ERNIE's collectives, and no other model loads the ERNIE library. For the same reason the ERNIE-5.5 profiles run as their own server and are not in the Sandbox.

Not ported: the two-rank and four-rank all-reduce wire changes (coded_u4, wht12, the push-first `ar_mhc_post` and `ar_rmsnorm_had_quant`, PR #7's windowed exchange), which bypass Brilliance's acknowledged resend exchange over the host mailbox; the next-layer expert prefetch stream (`RADIANCE_ERNIE_XP`), which Windows' HIP backend has no stream for; the mHC WMMA kernels, which GLM-5.3 and DeepSeek-V4.1 share; the performance-only changes to shared kernels (the Y-fastest IQR MoE dispatch, zero-flat `moe_iqr`, `moe_gather10`, the vec8 binary ops, the wide bf16 GEMM split-K target, the i8 GEMM's eight-wave form); AQL chaining, which Windows does not use; and the fork's TTC server, kernel hot reload, KV compactor, arena ring and Linux PCIe power fix.

### DeepSeek-V4.1-Flash-1214, one process a card

`deepseek41-4card-wave4` (4), `deepseek41-2card` (2) use the Brilliance Runtime supervisor. The threaded two-card alternative is `deepseek41-2card-oneproc`. Stop the current process before switching.

### ERNIE-5.5-Flash-Preview, one process a card

The same container, [process-per-card](#one-process-a-card-process-per-card).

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
the 5,000-token input from the README and reached 61.92 tok/s.

### GLM-5.3-Flash IQR-V4

**Preview** on four cards. Profile: `glm53-flash-4card-ppc-decode-mtp`. [AustinM731's IQR-V4 + native MTP](https://huggingface.co/AustinM731/glm-5.3-flash-iqr-v4-mtp), `glm53-flash-iqr-v4-mtp.rad`, 162.60 GiB, keeps the base layers and vision tower and adds an MTP head. The profile uses one process per card and native MTP depth 2, with 64K context and one request at a time. It passed text, tools, thinking and a picture request at 4,096 patches. Each rank keeps its vision tower in host RAM. The test plan pinned 73.39 GiB in total and projected an 87.44 GiB peak. Allow 94 GiB available including the reserve.

On the test machine's R9700s at −20% board power, −50 mV and 2518 MHz VRAM, the profile with extra VRAM reserved measured 41.4 tok/s at one stream and 59.8 tok/s total at four with a 16K context and four-slot override (the 2026-12-11 speed card). Cold 2K prefill was 1,193 tok/s, compared with 1,258 tok/s with drafting off on the same container and layout. Drafting matched all nine full greedy token sequences. The base container is a smaller download (158.94 GiB) with drafting off.

`animusnull/glm-5.3-flash-iqr-v4`, `glm53-flash-iqr-v4.rad`, 158.94 GiB; IQR-V4 routed experts, an IQ8R trunk, the vision tower, no MTP layer; MIT.

**Preview** on four cards. Profiles: `glm53-flash-4card-ppc-decode`, `glm53-flash-4card-ppc`, `glm53-flash-4card`. All three serve text, tools, reasoning
and pictures. They use one 64K session, an int8 latent cache and no drafts.
Keep `kernels: glm,libr4d,libavx,libref` in that order. The templates
always think. Use `reasoning_effort: low` for the shortest reasoning.

- With [one process per card](#one-process-a-card-process-per-card), each
  card holds a quarter of each expert. The profiles share a 48 GiB pinned
  pool and keep the vision tower in host RAM. Allow 86 GiB available.
  `glm53-flash-4card-ppc-decode` uses dynamic placement. It reached
  31.91 tok/s on the first 5K request and 38.39 across three by median,
  up from 31.30 with fixed placement. `glm53-flash-4card-ppc` stages experts
  for prefill. It decoded at 30.24 tok/s with the first token at 4.15 s.
- For the Sandbox, `glm53-flash-4card` uses one process and keeps vision
  on the cards. Each rank holds 72 whole experts per layer. Experts outside
  VRAM use 18 GiB pinned and up to 40 GiB of ordinary RAM in total. The
  measured layout read no experts from disk. It decoded at 10.51 tok/s.
  Switching between the two expert splits can change the text.

### GPT-OSS 120B IQ4R-V4

**Preview** on four cards. Profile: `gpt-oss-120b-iq4r-v4-4card`. [AustinM731's IQ4R-V4 container](https://huggingface.co/AustinM731/gpt-oss-120b-iq4r-v4) serves text, reasoning and Harmony tool calls with a 32K context and up to four concurrent requests.

### Mistral Medium 3.5 128B Q4_K_M

Mistral Medium 3.5 is not in the [recommended list](#recommended-quant-one-per-model-family): it was not retested for this release, and the figures here come from earlier releases' checks.

`dad-vibes/Mistral-Medium-3.5-128B-Q4_K_M-rad`, `mistral-medium-3.5-128b-q4_k_m.rad`, 73.02 GiB in eight parts that `-Fetch` joins; bartowski's GGUF imported bit for bit, Q4_K, Q5_K and Q6_K as it holds them; Mistral AI's Modified MIT.

**Preview** on four cards (TP4): chat, tools and thinking (`[THINK]`, `reasoning_effort` through `chat-template-kwargs`); 32K x 2, bf16 KV, every weight on the cards, about 24.8 GiB a card. On the checked prompts its greedy answers match llama.cpp's CPU run of the same GGUF: identical prompts and token ids, identical replies. About 22 tok/s single-stream decode; 74 in all at eight streams and prefill about 510 tok/s at 2K and 8K on an earlier 0.4.1 build; a 64K-token prompt was answered with a 68K-context variant. With Mistral's EAGLE drafter (`dad-vibes/Mistral-Medium-3.5-128B-EAGLE-rad`, `medium-eagle-q8_0.rad`, 3.04 GiB, a file of its own; on by default in `mistral-medium-35-4card`, `-Draft off` serves it plain) its output was byte-identical on those checks and it used about 26.05 GiB a card. The 2026-12-11 speed card measured 27.8 tok/s for one stream, 39.8 total at two and 42.4 at four on a copy of the profile with four request slots. Not soaked. Profiles: `mistral-medium-35-4card`, `mistral-medium-35-4card-eagle`

**Preview** on four cards. Profile: `mistral-medium-35-4card-vision`. It uses the Pixtral sidecar and EAGLE by default. The sidecar was written with `rad-sidecar` from bartowski's bf16 mmproj (`dad-vibes/Mistral-Medium-3.5-128B-vision-rad`, `mistral-medium-3.5-pixtral-sidecar.rad`, 4.99 GiB). `-Fetch` gets both files with the model. The tower stays in VRAM and serves one 32K request at a time. Use `-Draft off` to keep pictures and disable drafting. Greedy text matched drafting off on 7 of 8 golden prompts, with one near-tie at token 50. All six picture answers matched in token IDs and text. EAGLE accepted 50.2–51.0% of picture-prompt draft tokens across two runs. Bus 32 peaked at about 28.86 GiB with all four Radeon AI PRO R9700s at −20% power, −50 mV, and stock 2518 MHz VRAM.

### Mistral Medium 3.5 128B Q4_K_S with the EAGLE drafter

`dad-vibes/Mistral-Medium-3.5-128B-Q4_K_S-EAGLE-rad`, `mistral-medium-3.5-128b-q4_k_s-eagle.rad`, 71.05 GiB in eight parts; bartowski's Q4_K_S with the drafter appended by `rad-drafter --into`; Mistral AI's Modified MIT.

**Preview** on four cards: as the Q4_K_M row, text and tools, three EAGLE drafts from the same file; about 24.8 GiB a card. The 0.4.2 test machine measured 28.7 tok/s for one stream and 39.6 total at two. In the earlier A/B, output was byte-identical with the drafter on and off. Its greedy answers agree with llama.cpp's CPU run of the Q4_K_S GGUF except where two tokens nearly tie. Profile: `mistral-medium-35-4card-q4ks-eagle`

### Ministral 3 3B Instruct 2512 bf16

`mistralai/Ministral-3-3B-Instruct-2512-BF16` converted with `rad-convert --arch ministral3` with the Pixtral tower, 7.9 GiB; Apache 2.0; text and pictures.

**Runs** on 1 card: the validation model for Mistral Medium 3.5's decoder and pictures; 32K x 4, bf16 KV; chat, a tool call and pictures checked, its next-token distributions close to Hugging Face transformers' fp32 reference. No published container: convert it yourself, on the CPU. Profile: `ministral3-3b-1card`

### Other upstream models

Not qualified on Windows. The package carries many of upstream's architecture plugins, but no other model and modality has been run here ("Find your model file", below). Speech-only and music-only models cannot serve in this build (speech synthesis and music are refused, "Upstream features")

**Preview** for the Sandbox fleet. Profile: `sandbox`.
On one card, switching to LTX produced a VRAM-admission 503. LTX served a video when it was
the first model loaded in a fresh Sandbox. [Qualification evidence](#qualification-evidence)

For Qwen3.8-Flash-Next IQR-V4 on two cards, **safe `flashnext-2card`** is the recommended
**Supported** profile, with the exact wire and copy engines (SDMA) off by default.
The lossy wire (`tp-wire: wht6`, with SDMA on) was shipped as `flashnext-2card-fast` until 0.4.1, which
removed that profile; it ran model listing, chat, streaming, four concurrent requests and a clean stop.
On the test machine's R9700s on PCI buses 3 and 9, wht6 gave about 10% faster prefill for
32K–128K prompts. The compressed wire is lossy and can change greedy text. Its measured effect
on next-token probabilities was comparable to changing the prefill chunk size or KV cache
precision, and all 124 greedy test answers matched. With the exact wire, SDMA preserved greedy
output in sequential drafter tests. Prefill was unchanged with SDMA, and its decode gain was
inconclusive.

**A faster prefill for long prompts, opt-in:** `.\serve.ps1 flashnext-2card -Bus 3,9 -Env
BRILLIANCE_TP2_PIPELINE=1`. A long prompt prefilled alone in a step
wider than one expert pass (the profiles' 6,144-token steps) sends each layer's two-card exchange in
pieces on a second stream while the next piece is computed; the attention and recurrent layers
still run the whole step at once. Other steps keep the usual schedule: several requests in one
step, short steps, draft and verify passes, pictures and audio, active control vectors, a
checkpoint inside the step, and `prefill-span-pass: step`. It is off by default.
On the exact wire it gives the same greedy tokens as without it, at the same batch shape and
drafting settings, with the copy engines on or off. Its exchange has the same protection as the
others (known issue 1): a lost write is re-sent, and one past the limit stops the server with
status 70. This was checked on the exact wire and, for lost writes and a stuck block, with
wht6 (`tp-wire: wht6`).

Containers of the 0.2.2 era (whole-model FP8, EXL3, the old Flash-Next FP8/IQ4R, GLM-5.3-Flash
MXFP4, Brilliance 0.2.2's DeepSeek-V4.1 containers, Gemma 4 FP8) are not read, and neither are
0.3.1's two Inkling 2 containers, nor, since 0.3.3, mikoskinen's EXL3 DeepSeek-V4.1 container.
For DeepSeek-V4.1, use the [1214 container and matching template](#deepseek-v41-flash-1214-iqr-v4-u2fast).
[Deprecated and unsupported models](#deprecated-and-unsupported-models)
lists each old file with its replacement.

### 16 GB cards (RX 9070 series, RX 9060 XT 16 GB)

The `-16g` profiles serve the same containers as their 32 GB profiles on one 16 GB card. Each holds the card to 14 GiB (`gpu-memory-mib: 14336`), counting what the driver and the desktop already hold on it, and requests two slots at a shorter context. The tiered ones (Qwen4-35B-A3B, Ornith 1.5 35B-A3B, Inkling 2 Mini) keep the routed experts that don't fit in a pinned host pool and read them over PCIe; the README's "16 GB cards" table gives each profile's card peak and pinned system RAM.

Desktop prefers the matching `-16g` profile when the same model has several layouts. If other programs
hold VRAM, the engine may reduce the loaded limits on a single discrete card with tiered experts
(`placement: expert_tiered`, or the default `auto`). It first keeps the full context with fewer
parallel requests, then tries one request at a shorter context
down to 16,384 tokens (never increasing a shorter request). Eligible Qwen4 and Inkling containers can
then read routed experts from the `.rad` through bounded buffers in the existing host pool.
Brilliance tries to keep the entire overflow in ordinary RAM, leaving at least 6 GiB free. If
that check fails, the startup notice says the experts will be read from disk instead. Even with
0 B on the drive at startup, evictions from the pinned pool can cause later reads. Disk reads can
be much slower. An explicit `expert-ram-mib` takes precedence, including zero to skip the store.
Set `weights-disk-tier: false` to prevent the whole fallback. If no layout fits,
close GPU-heavy programs and retry. Check the ready message, log or `/v1/models` capabilities for
the actual limits. This does not change your profile or apply to multi-card loads.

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

## Qualification evidence

These labels come from a full qualification run of a packaged build (`Brilliance-0.3.0-alpha.5-88bd8fc-win64`).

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

## Find your model file

What `model:` can name, and what has been run on Windows, by the file you have. Status words are
the ones in "Models and card counts"; "not run" means no Windows evidence either way. For a copy
of Gostar77's removed IQ6R download, see the [local profile notes](#qwen4-35b-a3b-iq6r-with-mtp-gostar77s).

**Served directly.** A `.rad` container, or a checkpoint folder upstream serves at its own
precision (`model:` names the folder).

| File or folder | From | Run on Windows | APIs checked |
|---|---|---|---|
| `qwen3.8-27b-iq4r-l-v4.rad` | `StillDeadcode/qwen3.8-27b-iqr-v4` | 1 card: **Qualified**. Profile `qwen27-preview` | Chat Completions, Responses, Messages, streaming, tools, reasoning, pictures and video in, grammars, `/v1/completions`, `/completion`, `/infill` |
| `qwen3.8-27b-iq8r-v4.rad` | `StillDeadcode/qwen3.8-27b-iqr-v4` | 1 and 2 cards: **Soak-clean**. Profiles `qwen27-iq8r-1card`, `qwen27-iq8r-2card` | Chat, streaming |
| The repository's other sizes (`qwen3.8-27b-iq2r-v4.rad` and the rest) | `StillDeadcode/qwen3.8-27b-iqr-v4` | Not run | - |
| `qwen3.8-next-flash-iqr-v4.rad` | `StillDeadcode/qwen3.8-next-flash-iqr-v4` | **Supported** on `flashnext-2card` (safe) and `flashnext-4card`. **Runs** on `flashnext-2card-512k` (512K, static YaRN). 1 card: **Preview** on `flashnext-1card` | Chat, streaming; upstream 2.2's drafting options and control vectors |
| `minicpm5-2b-iq8r.rad` | `StillDeadcode/minicpm5-2b-iq8r` | 1 card **Qualified** for the local first run and tested text and tool APIs. CPU kernels **Preview** with drafting off (`-Cpu`). Profile `minicpm5-2b-1card`. [Qualification evidence](#qualification-evidence) | Chat Completions, Responses, Messages, streaming and tools. Cancelling an active decode is unverified |
| `ltx-2.5-distilled-iq8r.rad` | `StillDeadcode/radiance-ltx-2.5-distilled-iq8r` | 1 card **Qualified** with Windows Media Foundation H.264 (`h264_mf`). AMD AMF encoding is not yet qualified. Profile `ltx-2.5-1card`. [Qualification evidence](#qualification-evidence) | Standalone `/v1/videos` text and image-reference jobs, including in-progress cancellation |
| `deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad` | [`Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD`](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD) (MIT) with `deepseek41-1214-minja.jinja` | **Runs** on `deepseek41-4card-wave4` (4), `deepseek41-2card` (2), `deepseek41-2card-oneproc` (2, unverified) | 1214 text generation checked on TP2 and TP4 with one process per card |
| `inkling-2-mini-iq4r-v4.rad` | `StillDeadcode/inkling-2-mini-iq4r-v4` | 1 card: **Preview**, with its DFlash2 drafter. Profile `inkling2-mini-iqr-v4-1card` | Chat Completions, Responses, Messages, streaming, tools, pictures in |
| `Hy4.1-Flash-INT4-W4A8-FP8-Radiance-DFLY2.rad` | `dad-vibes/Hy4.1-Flash-INT4-W4A8-FP8-rad-DFLY2` | **Preview**. `hy41-4card` (4) | Chat Completions, streaming, tools, pictures and video |
| `hy41-flash-iqr-v4-4.66bpw.rad` | `Pearcenator/Hy4.1-flash-IQR-V4-4.66bpw-RAD` | **Preview**. `hy41-iqr-4card` (4, recommended) | Chat Completions, streaming, tools, pictures and video |
| `hy41-flash-ktq-m350.rad` | `Dyluhn/Hy4.1-flash-KTQ-3.5bpw-radiance` | **Preview**. `hy41-ktq-2card` (2, recommended), `hy41-ktq-4card` (4) | Chat Completions, streaming, tools, pictures and video |
| `hy4-flash-exl3-v3-m410.rad` | `keptn/hy4-flash-exl3` | 4 cards: **Preview**, recommended. Profiles `hy4-4card-m410`. 2 cards: not run | Chat Completions, streaming, tools |
| `hy4-flash-exl3-v3-m300.rad` | `keptn/hy4-flash-exl3` | 2 cards: **Preview**, recommended. Profiles `hy4-2card-m300` and `hy4-2card-m300-batch2048`. 4 cards: not run | Chat Completions, streaming, tools |
| `hy4-flash-exl3-v3-m350.rad`, `hy4-flash-exl3-v3-m450.rad` | `keptn/hy4-flash-exl3` | Not run (no profile) | - |
| `hy4-flash-iqr-v4-u3.rad` | `keptn/hy4-flash-iqr` | 2 and 4 cards: **Preview**. Profile `hy4-2card`; on 4 cards `hy4-4card-dfly-u4` with `-Model`. 1 card: not run | Chat Completions, Messages, streaming, tools |
| `hy4-flash-iqr-v4-np.rad` (u4) | `keptn/hy4-flash-iqr` | 2 and 4 cards: **Preview**. Profile `hy4-4card-dfly-u4`. 1 card: not run | Chat Completions, Responses, Messages, streaming, tools, pictures, video |
| `ernie55-iqr-v4-u3.rad` (requires `ernie55-chat-template.jinja`) | `eniga/ernie-5.5-flash-iqr-v4` | 2 cards, one process, **Preview**. Profile `ernie55-2card-iqr` | Text and tools |
| `ernie55-iq8r-dspark.rad` (with `ernie55-chat-template.jinja`) | `gostar77/ernie-5.5-flash-iq8r-dspark-radiance` | 4 cards: **Preview**. Profile `ernie55-4card`; one process a card: `ernie55-4card-ppc` (faster decode and prefill). 3 cards: loads, but its start warns (no profile). 2 cards: no profile; one process is refused at plan ([Not supported and refused](#not-supported-and-refused)). 1 card: not run | Chat Completions, streaming, tools, `/v1/completions` |
| `glm53-flash-iqr-v4.rad` | `animusnull/glm-5.3-flash-iqr-v4` | 4 cards: **Preview**. Profiles `glm53-flash-4card-ppc` and `glm53-flash-4card-ppc-decode` (one process per card), and `glm53-flash-4card` (one process). 2 cards: refused at plan on a 128 GB machine ([Not supported and refused](#not-supported-and-refused)). 1 card: not run | Chat Completions, streaming, tools, pictures, `/v1/completions` |
| `gemma4-31b-a4.rad`, `gemma4-12b-i8g.rad` | Archived sources: Desktop hides Download and `-Fetch` refuses. Select a local copy or pass `-Model`. | 1 card: **Qualified**. Profiles `gemma4-31b-1card`, `gemma4-12b-1card` | Chat Completions, Responses, Messages, streaming, tools, pictures and video. Audio on 12B only |
| `qwen3.6-35b-a3b-iq8r.rad`, `qwen-image-2.1-iq8r.rad` | the repositories in "Models and card counts" | See each model's row there | See each model's row there |
| `qwen4-35b-a3b-iq4r-v4-df2.rad`, `qwen4-35b-a3b-iq4r-v4.rad` (davetha's and rkcth's), `qwen4-35b-a3b-iq8r.rad`, `qwen4-35b-a3b-iq8r-df2.rad` | `davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2`, `davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4`, `davetha/Qwen4-35B-A3B-Radiance-IQ8R`, `StillDeadcode/qwen4-35b-a3b-iq8r-rtn`, `rkcth/Qwen4-35B-A3B-Radiance-IQ4R-v4` | 1 card (davetha's IQ4R-V4 containers) and 2 cards (davetha's IQ4R-V4 with DFlash2, the IQ8R containers and rkcth's): **Preview**. Profiles `qwen4-35b-*` | Chat Completions, Messages, streaming, tools |
| `ornith-1.5-9b-iq8r.rad`, `ornith-1.5-35b-a3b-w4a8.rad`, `ornith-1.5-122b-w4a8-dflash2.rad` | `keptn/ornith-1.5-9b-iq8r`, `keptn/ornith-1.5-35b-a3b-w4a8`, `keptn/ornith-1.5-122b-w4a8-dflash2` | **Preview**. 9B and 35B-A3B on one card, 122B on four | Chat Completions, streaming, tools, pictures |
| `nemotron-3.5-bolt-e4b-i8g.rad`, `nemotron-3.5-bolt-e4b-a4.rad` | `keptn/nemotron-3.5-bolt-e4b-i8g`, `keptn/nemotron-3.5-bolt-e4b-a4` | **Preview** on one card | Chat Completions, streaming text, tools, pictures, video, audio |
| `nemotron-3.5-bolt-74b-a9b-w4a8.rad` | `keptn/nemotron-3.5-bolt-74b-a9b-w4a8` | **Preview** on two cards | Chat Completions, streaming text, tools, pictures, video |
| `cascade3-iq6r.rad`, `nmcasc-iq4r-v4.rad` | `kr4ckhe4d/Nemotron-Labs-Cascade-3-30B-A3B-Radiance-IQ6R`, `freqmodn/Cascade-3-30B-A3B-rad-iq4r-v4` | **Preview** on one card | Chat Completions, Responses, Messages, streaming, tools |
| `muse-glimmer-30b-iq8r-dflash.rad`, `flux-3-klein-iq8r.rad`, `krea-2-turbo-iq8r.rad` | `StillDeadcode/muse-glimmer-30b-iq8r-dflash`, `StillDeadcode/radiance-flux-3-klein-iq8r`, `StillDeadcode/krea-2-turbo-radiance-iq8r` | **Preview**: Muse Glimmer on 2 cards, FLUX.3 [klein] and Krea 2 Turbo on 1. Profiles `muse-glimmer-30b-2card`, `flux3-klein-1card`, `krea2-turbo-1card` | Chat Completions, Messages, streaming, a picture in (Muse Glimmer); `/v1/images/generations` (both), `/v1/images/edits` (FLUX.3) |
| The folder `Qwen3-ASR-1.7B-hf` | `Qwen/Qwen3-ASR-1.7B-hf`, as it ships | 1 card: **Qualified**. Profile `qwen3-asr-1card` | `/v1/audio/transcriptions`, `/v1/realtime` |
| The folder `Nemotron-3.5-Rerank-8B-BF16` | `nvidia/Nemotron-3.5-Rerank-8B-BF16` @ f88f8d91, as it ships; `-Fetch` fetches the folder | 1 card: **Qualified**. Profile `nemotron-rerank-1card` | `/rerank`, `/v1/rerank` |
| `qwen4exp-swift15-rad2-l.rad` and the `-tier-s` repository's container (Swift-1.5-Qwen3.8-Flash-Next) | `frank8465/Swift-1.5-Qwen3.8-Flash-Next-radiance2-tier-l`, `frank8465/Swift-1.5-Qwen3.8-Flash-Next-radiance2-tier-s` | Not run: not yet tested on Windows, no profile | - |
| Any other upstream container or checkpoint | upstream's model list | Not run | - |

**Converted first.** These inputs are not served as they are: `bin\rad-convert.exe` (CPU only on
Windows) writes a `.rad` from them, and the `.rad` is what `model:` names.

| Input | Converted to | Run on Windows | APIs checked |
|---|---|---|---|
| The folder `google/embeddinggemma-2` (its `model.safetensors`), no recipe | `embeddinggemma2-bf16.rad`, 1.40 GiB | 1 card and the CPU kernels: **Qualified**. Profile `embeddinggemma2-1card` | `/v1/embeddings` |
| `sd_xl_base_1.0.safetensors` (`stabilityai/stable-diffusion-xl-base-1.0`), with the recipe `share\radiance\recipes\sdxl-bf16.recipe` and CLIP's `tokenizer.json` (`--tokenizer`) | a bf16 `.rad`, 6.39 GiB | 1 card: **Qualified**. Profile `sdxl-1card` | `/v1/images/generations` |

**Not served, on any platform.** Upstream 2.2 refuses at startup a container whose weights are
block FP8, MXFP4, M2XFP4 or ParoQuant, naming the first such weight; an int8 or bf16 container of
the same model is the alternative where one exists. Two MXFP4 cases are served: ERNIE-5.5's routed
experts, which its plugin reads as stored (Radiance 2.4), and the MXFP4 in the DFlash2 drafters the
published containers carry. The 0.2.2-era containers above are not read
either ([Deprecated and unsupported models](#deprecated-and-unsupported-models)).

**Look inside a container before loading it.** `rad-info` reads a container's header without a
card and without loading the model:

    .\bin\rad-info.exe D:\models\hf\StillDeadcode\minicpm5-2b-iq8r\minicpm5-2b-iq8r.rad

It prints the architecture, the model it was converted from (`model`, `created by`) and the
metadata; `--recipe` prints the recipe it was converted with, and `-v` lists every weight with its
encoding. It does not say whether this build serves the container: match the file against the
tables above, then let `.\serve.ps1 <profile> -Check` validate the YAML that names it.

## Community containers tested on Windows

These are community conversions, not shipped profiles: Brilliance ships no profile for them, and
they carry no status word. Each was loaded on the test machine (each R9700 at -20% board power,
-50 mV, the stock VRAM clock) with a shipped profile's settings and only the changes listed, and
checked once with the endpoint checks named. They have not been benchmarked, soaked or stopped
under load. Each is uncensored or abliterated (safety tuning removed) by its author; Noct-Q makes
adult content. To try one, copy the named profile, point `model:` at the file and add the listed
settings; each keeps its own licence.

| Container | Layout and settings that matter | Result | Known limit | Licence |
|---|---|---|---|---|
| Qwen3.8-Flash-Next uncensored IQR-V4 ([`davetha/qwen3.8-flash-next-uncensored-iqr-v4`](https://huggingface.co/davetha/qwen3.8-flash-next-uncensored-iqr-v4), `qwen3.8-flash-next-uncensored-iqr-v4.rad`, 112.85 GiB) | 2 cards: `flashnext-2card`'s settings, model swapped. 4 cards: `flashnext-4card`'s settings, model swapped (30.2 GiB of each card) | Both pass: chat, Responses, Messages, streamed and whole; tools; malformed requests; on four cards a picture too. Greedy text agrees between two and four cards except on open-ended prose | As Flash-Next's own (known issues 1 and 8) | Qwen Community Licence 1.0 |
| Noct-Q V4 uncensored IQ8R, a Qwen-Image 2.1 fine-tune ([`StillDeadcode/radiance-noctq-v4-uncensored-iq8r`](https://huggingface.co/StillDeadcode/radiance-noctq-v4-uncensored-iq8r), `noctq-v4-uncensored-iq8r.rad`, 16.13 GiB) | 1 card: `qwen-image-1card`'s settings with `max-model-len: 8192`. Send the model card's settings with each request: `num_inference_steps` 25, `true_cfg_scale` 3 and a `negative_prompt` | Passes: `/v1/images/generations` (PNG, JPEG, WebP, sizes, `n`; the same seed repeats its bytes; 1024x1024 in about 25 s, 2048x2048 in about 146 s) and `/v1/images/edits` with a reference picture, and with a reference and a mask. Long prompts are accepted (a 1,400-word prompt, which SDXL refuses) | Adult content. Known issue 13's colour noise was not seen in the edits tried | Qwen Research Licence, non-commercial |
| Huihui Gemma 4 31B it abliterated W4A8 ([`rkcth/Huihui-Gemma-4-31B-it-Abliterated-Radiance-W4A8`](https://huggingface.co/rkcth/Huihui-Gemma-4-31B-it-Abliterated-Radiance-W4A8), `huihui-gemma4-31b-it-w4a8.rad`, 20.40 GiB) | 1 card: `gemma4-31b-1card`'s settings (32K x 2, thinking off) with `num-speculative-tokens: 0`: the file has no MTP head. Its card names a Radiance fork; this build's own Gemma 4 support loads it | Chat passes: chat, Responses and Messages, streamed and whole; every tool check, typed arguments included, and tool round trips; a picture and a video. Audio answers 501 | The weights write a tool's array argument as JSON text (`"[\"vegan\", \"gluten-free\"]"`) where Gemma 4 writes a list. Since 0.3.2 the Gemma 4 reply parser decodes such text when the tool's schema declares an array or an object, so the argument arrives as a list. The log warns at load that the file's embedded chat template is outdated; this is harmless, and the stock Gemma 4 template (`override-chat-template`) silences it | Apache License 2.0 |

## Deprecated and unsupported models

For deprecated or unsupported model files and profiles, download the replacement in the last column
instead. No conversion is needed. `serve.ps1` recognises an unsupported model before it loads anything (by
its file name, its Hugging Face repository, a renamed `.rad`'s header, or a checkpoint folder's
`config.json`) and stops with a message naming what it found, since when it is not served, and what
to use instead. A removed profile name gets the same answer instead of "no profile", and a
`-Fetch` line naming one of these files is refused before any download. `bin\radiance.exe`
started directly refuses them too, with its own reason.

| What you have | Not served since | Use instead |
|---|---|---|
| Inkling 2 Mini IQ8R, `inkling-2-mini-iq8r.rad` (`StillDeadcode/inkling-2-mini-iq8r`); 0.3.1's profile `inkling2-mini-1card` | 0.3.2 (Radiance 2.3) | `inkling-2-mini-iq4r-v4.rad`, 14.43 GiB (`StillDeadcode/inkling-2-mini-iq4r-v4`), profile `inkling2-mini-iqr-v4-1card`: `.\serve.ps1 inkling2-mini-iqr-v4-1card -Fetch -Bus <bus>` |
| Inkling 2 Mini with DSpark, `inkling2-mini-i8-vl-dspark.rad` (`gostar77/inkling2-mini-i8-dspark-radiance`); 0.3.1's profile `inkling2-mini-dspark-1card` | 0.3.2 (Radiance 2.3) | The same |
| Any Inkling 2 container with the release's DSpark drafter (`draft.model_type inkling2_dspark`) | 0.3.2 (Radiance 2.3) | The same |
| 0.2.2's `qwen3.8-27b-exl3-6.00bpw-plain.rad` and `qwen3.8-27b-fp8.rad`; 0.2.2's profiles `qwen3.8-27b-exl3`, `qwen3.8-27b-fp8`, `qwen3.8-27b-iq8r` | 0.3.0 | `StillDeadcode/qwen3.8-27b-iqr-v4`: `qwen3.8-27b-iq4r-l-v4.rad` with `qwen27-preview`, or `qwen3.8-27b-iq8r-v4.rad` with `qwen27-iq8r-1card` / `qwen27-iq8r-2card` |
| A block-FP8 checkpoint folder (`quant_method: fp8`, 128 x 128 blocks), such as `Qwen/Qwen3.8-27B-FP8` | 0.3.0 | Its published IQ8R or IQR-V4 `.rad` (for Qwen3.8-27B, the row above), or a conversion with an IQ8R recipe |
| 0.2.2's `qwen3.8-next-flash-fp8-iq4r-moe.rad` and `qwen3.8-next-flash-uncensored-fp8-iq4r-moe.rad`; 0.2.2's profiles `flashnext`, `flashnext-standard`, `flashnext-uncensored`, `flashnext-tp4`, `flashnext-tp2x2` | 0.3.0 | `qwen3.8-next-flash-iqr-v4.rad` (`StillDeadcode/qwen3.8-next-flash-iqr-v4`) with `flashnext-2card` or `flashnext-4card` |
| 0.2.2's profiles `deepseek41`, `deepseek41-tp4`, `deepseek41-tp2x2` | 0.3.0 | Use `deepseek41-4card-wave4` (4), `deepseek41-2card` (2) with `deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad` and its matching template. |
| 0.2.2's `glm-5.3-flash-mxfp4.rad`; profile `glm53-flash-tp4` | 0.3.0 | `glm53-flash-iqr-v4.rad` (`animusnull/glm-5.3-flash-iqr-v4`) with `glm53-flash-4card-ppc` or `glm53-flash-4card` |
| 0.2.2's `gemma4-26b-a4b-dflash-fp8.rad`; profile `gemma4-26b-a4b-fp8` | 0.3.0 | No 26B-A4B profile; `gemma4-31b-1card` or `gemma4-12b-1card` |
| A `.rad` of an older format version | 0.3.0 | The model's current container |
| DeepSeek 1214 TP4 with a 16 GiB host pool | 2026.12.18-r2 | Choose `deepseek41-4card-wave4` for DSpark or `deepseek41-4card-heat36` for BF16. Check available system RAM before switching. |
| DeepSeek-V4.1-Flash-1017 UD-IQ1_S | Deprecated in 2026.12.17 | Use `deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad` and `deepseek41-1214-minja.jinja` from `Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD` with `deepseek41-2card` or `deepseek41-4card-wave4`. |
| mikoskinen's EXL3 DeepSeek-V4.1-Flash-1017 container, `deepseek-v4.1-flash-1017-exl3-2.25bpw.rad` (`mikoskinen/DeepSeek-V4.1-Flash-1017-exl3-2.25bpw-rad`) | 0.3.3 (Radiance 2.4) | Use the current 1214 model and template listed above. Radiance removed format-14 support. |

### Profiles removed in 0.4.1

These profiles were measurement variants or duplicates. Their models still load: use the
profile in the last column. Started by one of these names, `serve.ps1` stops and names its replacement.

| Removed profile | Use instead |
|---|---|
| `qwen27-8k-plain` | `qwen27-preview` with `-Draft off` |
| `qwen4-35b-1card-df2-nodraft` | `qwen4-35b-1card-df2` with `-Draft off` |
| `qwen4-35b-1card-df2-ngram-ram` | `qwen4-35b-1card-df2`; for a pinned n-gram table, set `ngram-placement: ram` in a copy |
| `flashnext-2card-fast` | `flashnext-2card`; for the lossy wire, set `tp-wire: wht6` in a copy |
| `hy4-4card-dfly` | `hy4-4card-m410`, or `hy4-4card-dfly-u4` with `-Model` naming the u3 file |
| `hy4-2card-u4` | `hy4-2card-m300`, or `hy4-2card` (u3, faster than u4 on two cards) |
| `hy4-2card-dfly` | `hy4-2card-m300` (the EXL3 m300 file with the DFly2 drafter, faster), or `hy4-2card` (u3, drafting off) |
| `ernie55-4card-iq3rs` | `ernie55-4card-iq3rs-ppc-dspark` or `ernie55-4card-iq3rs-dspark`, with `-Draft off` for no drafting |
| `ministral3-3b-1card-vision` | `ministral3-3b-1card`, which reads pictures too |

## Windows memory budget

`serve.ps1 <profile> -Advise`, the launcher, Fleet, process-per-card jobs and live pin requests use
the same Windows host-memory rules. A zero pin cap leaves no space; an unavailable reading isn't a
positive fit. Planning keeps at least 6 GiB of RAM available, Fleet reserves 8 GiB for loads and
parking, and live pins recheck available RAM. Freeing VRAM alone won't fix a host-memory refusal.

If other programs are using VRAM when startup runs out of card memory, the error lists those
programs. Host memory shortages, failed pins and cancelled Fleet loads no longer trigger that
advice. If a multi-card start runs out of memory while setting up communication, it releases
the resources allocated for that exchange and tells the other cards to stop waiting.
Fleet retries the load if another load was in progress at the time.

Desktop checks a profile's pinned pool against the room left after staging for the cards each process
sees. **Switch** checks the estimated RAM for the replacement before stopping the running model.
If the machine report is missing or unusable, Desktop labels its estimates. A hint is not a reservation.
See `docs/REFERENCE.md` in the package for the refusal reasons and `--machine-report --json`.

## Context, slots and the KV cache

A model's `max-model-len` is the longest context one request may reach, and `max-num-seqs` is how
many requests it runs at once. Together they do not reserve a full-length context for every slot:
the running requests share one KV cache, sized at load from the memory left on the cards. Its size
is in the log, in the line that starts `kv: the cache can grow to`. The shipped profiles, as the
0.3.0-alpha.3 package started them on the test machine (32 GiB cards):

| Profile | Requests x context | KV cache, a card | Full-length contexts it holds |
|---|---|---|---|
| `qwen27-preview` (1 card) | 4 x 32K | 131,072 tokens | 4.0 |
| `qwen27-iq8r-1card` | 4 x 16K | 55,616 tokens | 3.4 |
| `flashnext-2card` | 8 x 256K | 262,120 tokens | 1.0 |
| `flashnext-2card-512k` | 2 x 512K | 524,384 tokens | 1.0 |
| `flashnext-4card` | 8 x 256K | 919,452 tokens | 3.5 |

So `flashnext-2card` runs eight requests at once only while their contexts together fit about 262K
tokens; one full 256K context fills its cache. When the running requests need more than the cache
holds, the newest wait for room, and upstream's default lets a long prompt that fills the cache
partway be set back and computed again from its start. A machine with other cards, other memory or
other settings gets a different cache: read the `kv:` line from its own start.

Since 0.3.1 the cache never holds fewer tokens than one `max-model-len` request: the 0.3.0 table's
262,120 tokens for `flashnext-2card`, 24 short of 262,144, was a rounding loss, and the same start
now holds 262,260.

**A 512K context on two cards: `flashnext-2card-512k`** (**Runs**). Static YaRN (`rope-scaling:
yarn:2`, [docs/YARN.md](https://github.com/adamczhang/Brilliance/blob/main/docs/YARN.md)) over the 262,144 trained positions, `max-model-len:
524288`, two requests at once, a 9 GiB host pool a rank and an 8 GiB prefix host tier. On the test
machine (two R9700s at -20% board power, -50 mV and 2518 MHz VRAM; 125.5 GiB
of RAM), on the profile's container:

- **Startup.** Loaded in 17.8 s, holding 30.32 GiB a card. The cache holds 524,384 tokens (3.90
  GiB a card), one full 512K conversation. About 1.8 GiB of routed experts a card moved to the
  host pool (7.74 GiB a rank there, against 5.93 at 256K); 30.00 GiB pinned, against 24.10.
- **Retrieval.** Three six-digit codes hidden at 10%, 50% and 90% of seeded prose, asked for in
  order with thinking off: all three, in order, at 8K, 32K, 250K, 500K and 520K tokens.
- **Speed.** Prefill 5,611 tok/s at 250K (5,673 on `flashnext-2card`), 5,147 tok/s at 500K (97 s)
  and 5,181 tok/s at 520K (100 s). A second turn on the same 500K prompt hit the prefix cache for
  499,712 tokens and answered in 0.24 s. Decode of 1,024 tokens behind 500K: 227.8 tok/s with the
  MTP drafting stack (a continuation of the same prose, where drafts are accepted often).
- **Host memory.** At least 56.7 GiB stayed available through the 500K and 520K requests. The
  server committed 87.8 GiB (WDDM charges its VRAM to commit); the n-gram table's 47.68 GiB is page
  cache that memory pressure can reclaim.

YaRN is static, so it changes the output slightly at every length; `flashnext-2card` stays the
everyday profile. The streamed KV cache (`kv-resident`) is not needed for this and has not been run
on Windows. A card that also drives a display loses VRAM while the server loads: give that card
alone a larger reserve with `memory.card-headroom-mib: {CARD: MiB}`, so the other card keeps its
room for experts ([GUIDE-BRILLIANCE, "Messages and what they mean"](https://github.com/adamczhang/Brilliance/blob/main/docs/GUIDE-BRILLIANCE.md#messages-and-what-they-mean-guide-72)).

## Messages and tool search

On `/v1/messages`, a client can return `{"type":"tool_reference","tool_name":"lookup"}` in a
`tool_result`. Brilliance renders a note naming the tool. Include its definition in `tools`; a
reference by itself doesn't define a tool. A missing name is a 400 error.

Set `defer_loading: true` on tools you don't need immediately. Leave at least one tool active or the
request returns 400. A deferred tool joins the prompt and call grammar when a result in the submitted
history references it or `tool_choice` forces it by name. Replay the reference on later turns.
If the grammar exceeds the mask budget, the 400 response names `grammar-mask-limit` (64 MiB by
default, up to 256 MiB). Deferring unused tools avoids compiling masks for them.

## Tool calls and reasoning limits

Chat Completions and Messages accept models whose chat template writes Hermes-style calls,
`<tool_call>{"name":"read","arguments":{"path":"/a"}}</tool_call>`. The grammar picks one of the
declared tools and requires a JSON object for its arguments; it does not check each argument against
the tool's schema. In a streamed reply the call is reported once its closing tag arrives, so a
partial or malformed call does not start a tool and falls back to text. Without tools the tags are
ordinary text.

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
tags are up to eight tokens each. The limits count the reasoning itself, not the tags. A request that
sets a limit on a model whose tag is longer, or that has no reasoning block, gets HTTP 400. Card checks
covered Qwen3.8-27B and Qwen3-VL-4B-Thinking, both with single-token tags. Reasoning tags that
span multiple tokens have only been checked in host tests.

## Upstream features

| Feature | On Windows |
|---|---|
| Chat Completions, Responses, Messages; streaming; tools; reasoning | Qualified on Qwen3.8-27B. MiniCPM5-2B IQ8R is qualified on one card for the tested text and tool APIs, including streaming. Cancelling an active decode is unverified. [Qualification evidence](#qualification-evidence) |
| Grammars and structured output (`response_format`); `/v1/completions` and the llama-server routes (`/completion`, `/infill`) | Yes, checked on Qwen3.8-27B IQ4R-L-V4, one card; not qualified. Grammars and structured output (`response_format` json_object and json_schema, llama-server's `json_schema`, GBNF on `/v1/completions` and `/completion`), tool calls under their parameter schemas, `/v1/completions`, `/completion`, `/completions` and `/infill`. A GBNF `grammar` on chat is refused on Qwen3.8 with a 400 (its chat template produces no grammar for it): use `response_format` or `/v1/completions`. There is no regex constraint (upstream has none). `/infill` needs a model with fill-in-the-middle tokens (Qwen3.8 and MiniCPM5 have them). Its `content` can end with the separator token's text (`<\|file_sep\|>`), which upstream does not treat as an end of generation as llama-server does: a client should cut the completion there. See [Messages and tool search](#messages-and-tool-search) for deferred tools and grammar limits. |
| Pictures and video in requests (`image_url`, `video_url`) | Yes, through the bundled FFmpeg 8.1 (LGPL); see [model and input choices](#choosing-a-model-for-media). H.264 input is decoded by FFmpeg's built-in decoder; H.264 decoding is patent-encumbered, and no H.264 patent licence is supplied (`share/doc/radiance/third_party/THIRD-PARTY.md`, "H.264"). JPEG XL pictures are refused with a 400 ("JPEG XL images are not supported by this build; send PNG, JPEG or WebP"), by their bytes or an `image/jxl` data URL: the bundled FFmpeg is built without libjxl |
| Audio in requests, `/v1/audio/transcriptions`, realtime | Audio in an embeddings request: yes (FFmpeg decodes it; checked on EmbeddingGemma 2). Transcription and realtime: yes on Qwen3-ASR 1.7B, one card. `/v1/audio/transcriptions` takes wav, mp3, flac, ogg and m4a uploads, each word for word the WAV's transcript, and answers as json, text, verbose_json or a stream alike; `/v1/realtime` (OpenAI's protocol over a WebSocket) settles words while the audio streams and gives the transcript about 0.075 s after the commit, equal to the upload route's; 24 kHz audio is resampled. A model without the endpoint answers 501 with the reason (checked) |
| Image generation (`/v1/images/generations`) | Yes on SDXL base 1.0 bf16, one card, in these tests: converted on the CPU with `rad-convert` from Stability's single-file checkpoint and CLIP's `tokenizer.json` (9.6 s, 6.39 GiB written). PNG, JPEG and WebP (FFmpeg) as `b64_json`; `response_format: url` is refused with a 400; the same seed repeated its picture byte for byte; `n` 1-8 gave seeds s, s + 1, ...; a size off the model's grid was rounded down (1000x700 gave 992x672); about 5.4 s for one 1024x1024 picture at 28 steps. `/v1/images/edits` answers 501 on SDXL, which makes pictures from text only. Qwen-Image 2.1 IQ8R is also **Qualified** on one card, for generation ("Models and card counts"); its edits work for most seeds (known issue 13) |
| Video generation | Standalone text and image-reference jobs (`input_reference`) and in-progress cancellation are **qualified** on one card with LTX-2.5 distilled IQ8R and Windows Media Foundation H.264 (`h264_mf`). AMD AMF encoding (`h264_amf`) is not yet qualified. Videos are MP4 (H.264 and AAC), at most 161 frames (6.7 s) on Windows: upstream allows 321 on Linux, but the larger activation arena it reserves does not fit beside LTX-2.5 on a 32 GB card. The default order is `h264_amf`, then `h264_mf`. `BRILLIANCE_H264_ENCODER` accepts a comma-separated list of those names and can restrict them or change their order. `h264_amf` needs the AMD driver's AMF runtime (`amfrt64.dll`, installed with the driver) and opens its device on Windows' default display adapter. On the test machine it encoded on the AMD integrated GPU. `h264_mf` needs Windows Media Foundation's H.264 encoder, which Windows "N" editions lack until Microsoft's Media Feature Pack is installed. With neither, a video fails with the reason. Every MP4 says it is AI-generated in its metadata (`comment`: `ai_generated=true; model=...`, and `description`), without a visible watermark. No H.264 encoder implementation ships in 0.3.1 (`share/doc/radiance/third_party/THIRD-PARTY.md`, "H.264"). [Qualification evidence](#qualification-evidence) |
| Speech synthesis (TTS) | Not supported. The Windows build refuses `/v1/audio/speech`, `/audio/speech` and `/v1/audio/speech/stream` for every model: the POST routes answer 501 (`not_implemented_error`, "not supported in this build"), the WebSocket an error event and close 1008 |
| Music generation | Not served: it shares `/v1/audio/speech`, which the Windows build refuses (above). It needs MiniMax-Music3, which is not run on Windows |
| Embeddings | Yes: `/v1/embeddings` on EmbeddingGemma 2, on one card and on the CPU kernels. Text, pictures, audio and video inputs; batches; `dimensions`; base64; concurrent requests each get their own vector; an input past 8,192 tokens is refused with a 400 |
| Rerank | Yes: `/rerank` and `/v1/rerank` on Nemotron 3.5 Rerank 8B, one card. Text and picture documents; `top_n`, `return_documents`; scores bit-identical however the documents are batched or ordered; a pair past 32,768 tokens is refused with a 400, not truncated. Other models answer 501 with the reason (checked) |
| Multi-model fleet, routing, reload | Yes. The Sandbox fleet is **preview**. Switching to LTX on one card produced a VRAM-admission 503. Reload by `POST /admin/reload` or `tools\reload-server.ps1` (Windows' SIGHUP). The server rereads the profile used by `serve.ps1` or the service's copy under `%ProgramData%\Brilliance`, with `-Listen`, `-Port` and `-ApiKey` still applied. [Qualification evidence](#qualification-evidence) |
| Model switching | Yes. **One card visible: by parking** (HIP virtual memory on, below): the leaving model's memory is unmapped at its addresses and the weights come back from the container; nothing is kept in host memory. **Several cards visible: by unloading and reloading**, no parking. Now PAL's resource cache is off on every start (`GPU_RESOURCE_CACHE_SIZE=0`; an operator's value wins), so a model reloaded in the same process plans against the same VRAM as its first load (before, up to about 4 GiB a card less) and a park takes 0.06-0.33 s. Repeated switching on two cards: checked with Qwen3.8-Flash-Next and Qwen3.8-27B IQ8R, both at tp 2; not qualified. 40 requests alternating, each switch an unload and a reload (Flash-Next about 17 s, Qwen3.8-27B about 6 s), with no drift in free VRAM or pinned memory; requests queued on a load are served by one load; a model that cannot get room beside a pinned one is refused with a 503 and the pinned one serves on (the client's message reads "out of memory"; the log names the reason). In a fleet of several models on more than one card, give each model `gpu-memory-mib` (known issue 2) |
| Prefix cache, checkpoint snapshots, agent replay | Yes. Radiance 2.8 gives idle prefix tails back in root groups. Foreground sweeps check the 32,768-hash threshold after each group, so one large group can exceed it. |
| Document parts | Opt-in with `documents: true` for UTF-8 text files in chat. The Windows build reports the PDF reader unavailable. |
| Speculation: DFlash2, MTP | Yes |
| Upstream 2.2's drafting options: `draft-coupling`, `draft-verify` (token, block, traversal), `draft-depth: adaptive` with `draft-depth-load`, `draft-suffix` | Yes on Qwen3.8-Flash-Next, two cards; not qualified. Each serves; `draft-suffix` can change greedy text at near-ties (known issue 5, rechecked), the others matched the uncoupled base on the probe. Coupling and the traversal verify also work on Qwen3.8-27B's DFlash2. Where a model cannot take an option, the start is refused, naming why |
| `RADIANCE_DF2_LAWLESS=<n>` (upstream #898, opt-in): with `draft-depth: adaptive` on a block drafter (DFlash2, DFly2), a greedy row verifies n drafts instead of the whole block | Yes, opt-in, not set by any profile. Exact: greedy text is the target's whatever n is. Measured on Qwen4-35B-A3B IQ4R-V4 + DFlash2, one card, greedy, a trial profile with `draft-depth: adaptive`, n = 4 against unset: -9.5% at one stream (349 to 316 tok/s), +12% at four (473 to 531), +8% at eight (607 to 657). It helps several greedy streams and costs one; shipped Qwen4 profiles use `draft-window` instead and ignore it |
| Control vectors (upstream 2.2; more architectures in 2.3) | Yes on Qwen3.8-Flash-Next with the shipped vector, two cards, and on Inkling 2 Mini IQ4R-V4 with the shipped Inkling 2 vector (upstream's published one), one card; not qualified. The per-request field, the `MODEL:NAME` variant and `/admin/control-vector`; on Inkling 2 with speculation off, `off` and `"control_vector": false` gave the same greedy text as no vector. Gemma 4's architecture also applies control vectors (since Radiance 2.3): on Windows its settings start and refuse as documented, but no Gemma 4 vector ships, so steering on it is not checked. Qwen3.8-27B refuses the key at start, naming why |
| Tensor parallel | 2 cards: soak-clean when the weights fit the cards, supported when experts are read from host memory (known issue 1), on the exact wire (the default). Flash-Next's lossy `tp-wire: wht6` is opt-in. 4 cards: Flash-Next supported with every expert on the cards, soaked at 32K on its earlier settings before the same re-send and stop were added (known issue 1). Long-run stability is unproven on the current Flash-Next TP2 and TP4 profiles. TP4 stops are bounded without CPU load beside them; a stop beside a large build is untested (known issue 12). Hy4-flash, ERNIE-5.5-Flash-Preview and GLM-5.3-Flash are previews at four cards, ERNIE and GLM also [one process a card](#one-process-a-card-process-per-card); Hy4-flash and ERNIE-5.5 IQR-V4 are also previews at two. DeepSeek 1214 completed text generation on two and four cards. Full qualification is pending. 3 cards: ERNIE-5.5 loaded with warnings (experts read from the drive), no profile. 8 cards have not been run |
| Peer-to-peer between cards | No on Windows: collectives go through pinned host memory |
| Two-card all-reduce register form, coded wire and staged coded form (upstream since `3deabdae`) | No: they run only over peer-to-peer, so two-card collectives on Windows use the plain kernels through host memory |
| Upstream 2.2's launch-path speed-ups in the AQL backend: chained launches without the packet processor's acquire, the host data path flushed before each doorbell, the scalar cache emptied behind a chained wait, kept queues handed out oldest first, the expert prefetch stream's argument ring | No: Windows runs the native HIP backend, which has no AQL queues and does not chain launches. Upstream's two-card decode times for 2.2 (Flash-Next at tp 2: 11.2 ms a step at one stream, 12.4 in 2.1) come partly from these and from the peer-to-peer forms above, so they do not carry over to Windows as they are |
| Runtime LoRA on a rotated int8 trunk (`plugin/lora_plain`, upstream 2.2) | No: upstream builds the library by hand, the Windows build does not make it, and its source loads `libr4d.so` by name |
| `rad-convert`'s GPTQ step through OpenBLAS (upstream 2.2) | No: the Windows build has no OpenBLAS, so `libquant`'s GPTQ factorisations take upstream's single-threaded reference loops (upstream's own path without OpenBLAS; slower conversions, same method) |
| Dashboard | Yes; per card it shows load (GFX activity) and board power from the AMD driver's ADL (`atiadlxx.dll`, no admin needed). It shows the ADL junction temperature when available and falls back to the adapter temperature when Windows supplies it. Without ADL, load and power show as not available on Windows. Each model's page has a Monitoring tab (upstream's views) and a Brilliance **Sandbox** tab for a quick check: Start and Stop load and unload the model through `/admin/models/NAME/{load,unload}` (loopback callers only, as those routes are, unless the server has an API key), and a plain streamed chat over `/v1/chat/completions` kept in the page only. Start loads with `?hold=1`, so until Stop a plain API request for another model that needs its cards is refused (503, naming the hold) instead of evicting it. From another machine without a key, the page lists the models from the public `/v1/models` and opens each one's pages and Sandbox; the fleet overview and Start and Stop stay with the server's own machine. Checked against a stand-in server and on one card; not qualified |
| Terms of use (`GET /terms`) | Brilliance's own, not upstream's. The page the server shows the people it serves, linked from the dashboard and open without the API key: the shipped template `docs/TERMS-OF-USE.md`, which carries the use restrictions some model licences (LTX-2.5's, SDXL's) require operators to pass on, or the operator's own file named by `terms-file:` under `server:`. Operators who serve other people must adopt it as their own terms (`PREVIEW.md`, "Serving on the network"). `/terms/licenses` shows each listed model's full licence text, from the files the package carries in `share/doc/radiance/model-licenses`, by the same rules: open without the key, no model woken |
| Diagnose mode | Runs; the busy-host warning reads the CPUs' load over a quarter second |
| `rad-convert` | CPU only, by decision; `--gpus` refused. A real model converted: SDXL, 9.6 s on the CPU |
| `rad-export` (finetune to container) | Yes, with Python 3 (`bin\rad-export.cmd`, which runs the `py` launcher or `python` from PATH). It runs the package's `rad-convert` beside it and finds the recipes in `share\radiance\recipes`; `--rad-convert PATH` chooses another converter. From the unpacked folder: `.\bin\rad-export.cmd --list-recipes` lists them, and `.\bin\rad-export.cmd <checkpoint folder> -o <name>.rad` exports. Its exit status is rad-export's. Folding a LoRA adapter also needs torch and safetensors in that Python |
| Model fetch by repo id | Yes (`hfget.ps1`, curl.exe and PowerShell). A repository of several containers is refused before the download, not after it. `serve.ps1 -Fetch` fetches the model and any required template named by the profile and serves the verified copy without an edit to the profile. A renamed repository is recognized under both names: a copy in the old name's folder is used in place, and a new download goes to the new name's folder |
| Windows service (LocalSystem) | **Preview.** Host and dry-run setup checks cover the YAML, environment, key handling and recovery settings. Host tests also cover simulated service controls and console-mode health, API-key and stop checks. Elevated Service Control Manager (SCM) install, key ACL, graceful stop and detachment, boot and preshutdown, reinstall, and one-restart recovery remain unverified. The launcher's no-card guard blocks the no-GPU recovery drill when HIP enumeration succeeds. Review `-Install -WhatIf` before installing and check readiness after starting. See `SERVICE.md`. |
| Updating (`serve.ps1 -Update`, `-Rollback`) | Brilliance's own, new in 0.4.2. Each version is unpacked whole into `versions\<version>`, beside the running one, and a `current` link is switched to it. The ZIP is checked against the release's `.sha256` (and GitHub's digest) before it is unpacked, and every file against its `MANIFEST.json`. The first update turns an unzipped folder into that layout and keeps the user's profiles and files. Refused while a server from the install runs. A launch notice comes from a once-a-day check, off with `BRILLIANCE_NO_UPDATE_CHECK=1`. Checked by host tests against fake releases served from files: a fresh folder, the first update, refusals that change nothing, pruning, rollback, an interrupted switch, the channel and the notice. A download from GitHub itself has not been run by a test, since 0.4.2 is the first release with it. 0.4.1 and older have no `-Update` (README, "Updating") |
| Saved settings (`user\settings.json`, `serve.ps1 -Setup`) | Brilliance's own, new in 0.4.2: the model folder, the cards by card count, the port, local or network, the key policy (never the key itself), the update channel and check, a default profile and log folder. A switch wins, then the environment, then the file, then the default; the listener and the key take no environment layer. `-Install` puts the values in the service's environment. Checked by host tests with a stand-in radiance and card table |
| Scoop | A manifest is generated for each release (`extract_to`, `persist` of `user\`, a `brilliance` command, `checkver` and `autoupdate`). No bucket is published yet |
| Hang detection (`/health`'s `"stuck"`, `scheduler.stuck-exit`) | Partly, and differently from upstream. Upstream's guide describes Linux, where the backend watches the device's queues and `scheduler.stuck-exit` ends a stuck process so a supervisor restarts it. Windows' HIP shows no queue progress, so the Windows stall watch times the host instead: when a thread is blocked waiting on a card and nothing has completed for 5 s (no wait returned, and no stream's progress beacon moved: every 64th op a stream writes one into host memory, so a long healthy prefill is not a stall), the log names the stall; once that has lasted 60 s, `/health` answers 503 with `"status": "stuck"`. A stall that blocks no host wait is not seen. This `stuck` answer has not been seen on a real hang on Windows. **The process is never ended for a stall on Windows:** `scheduler.stuck-exit` is not acted on, so a hung server stays up and a service's recovery actions never restart it. Someone has to act: save its stacks (`tools/STACKS.md`), then stop it with Ctrl-Break (`tools\stop-server.ps1`); a drain that cannot finish keeps waiting rather than ending the process by force |
| `--ngram-placement ram=DIR` (one table shared by engines) | Yes: the table share on the CPU engine, and the native HIP backend maps the shared file for the cards (device tests). Not yet run end to end: the one tested model with an n-gram table, Flash-Next, needs two cards |
| `ngram-warm: true` (an n-gram table read into the file cache at load) | Brilliance's own. Since 0.3.1 it is off in `flashnext-2card` and `flashnext-4card`: the Windows gather now prefetches the rows it needs and reads ahead (`BRILLIANCE_NGRAM_PREFETCH`), and from a cold file cache decode, 8-stream throughput and prefill measured within about 1-2% with and without the warm on two and four cards, while the warm added about 9 s to each load. It stays available; no shipped profile turns it on. Under `ngram-placement: disk` the Windows gather reads the table through the container's mapping, so a row the file cache lacks is read from the drive mid-step; the warm reads the table once before serving (47.68 GiB for Flash-Next, into the Windows file cache, nothing pinned). It runs only when the available memory covers the table plus the larger of 6 GiB and the configured host headroom; otherwise the start goes on without it and the log says why. The cache is Windows' to reclaim: under memory pressure rows are read from the drive again. Measured on the test machine: the read took 18.9-21.0 s on two cards starting from a cold file cache, 6.0 s on two cards when much of the table was already cached, and 11.0 s in one four-card start; the load grows by that. On two cards from a cold file cache, prefill of fresh prompts (6K, 24K and 47K tokens, text the server had not seen) was 5.0-5.6x faster with the warm than without it; single-request outputs with the same seed were identical. Four cards' speed with and without it was not measured |
| Plugin SDK, out-of-tree plugins | The source build installs Brilliance SDK ABI 2 headers (Radiance ABI 53). Use `RAD_PLUGIN_ABI_LAYOUT_EXPORT` to export the layout and the Brilliance SDK ABI 2 descriptor. Rebuild older DLLs with this SDK. A kernel's `scratch` hook is sized with the same resolved plugin options (defaults, server settings, model overrides) that its `init` sees; a negative size refuses the request. Plugins that support `draft-hybrid-max` read the DFlash2 head depth from `brilliance.draft_head_spec`. |
| New in Radiance 2.4: the rotated 4- and 6-bit KV caches (`i4r`, `i6r`), `kv-host-tokens`, a live `max-in-flight`, fleet virtual model ids (`pool`) | Built, not run on Windows cards by the maintainers. Community evidence (2026-12-08, [issue #14](https://github.com/adamczhang/Brilliance/issues/14#issuecomment-7506316132), not our qualification): `i4r` on stock 0.4.0 (2f85cca), one R9700, `qwen4-35b-a3b-iq4r-v4-df2.rad`, five cold boots at 3x and 4x 262K with the `*_i4r` kernels; KV 6.22 GiB a card at 4x262,144 slots (5.70 KiB a token); no misses attributable to `i4r` in an i8 vs i4r A/B. `i6r` was not run. `kv-host-tokens`: see streaming KV below. ERNIE-5.5-Flash-Preview, also new in 2.4, is a preview on four cards (`ernie55-4card`, `ernie55-4card-ppc`, "Models and card counts") |
| New in Radiance 2.6: GPT-OSS | GPT-OSS 120B IQ4R-V4 is a four-card **Preview**. See [At a glance](#at-a-glance). |
| Desktop model switching | [Local Models](DASHBOARD.md#load-a-model) checks the profile, files, API key reference, port and estimated host RAM before stopping a managed server. This does not reserve memory or guarantee GPU placement. |
| Desktop Discover (Hugging Face lists) | Brilliance's own. [Discover](DASHBOARD.md#discover-models-on-hugging-face) lists the ten most downloaded and ten most liked Hugging Face repos with a `.rad` container. It asks Hugging Face anonymously only when opened or refreshed, and can be turned off in Settings. Repos that its searches don't return are missing. Fit badges are hints from names, tags, plugins and a size rule. Downloads use the usual review. Community containers are marked untested and load with a shipped profile of the same family, drafting off. They aren't qualified by the maintainers and may fail to load. |
| New in Radiance 2.6: Raon-1 mini, disaggregated prefill (`prefill-model`, handoff parcels), a disk-backed checkpoint store (`checkpoint-dir`), `prefix-cache-save`, copyless residents, a dense layer stager, trunk and attention sharding (`shard-trunk`, `shard-attn`), the CPU tail (`RADIANCE_CPU_TAIL`) | Built, not run on Windows cards; the Windows ports of their file, process and wait calls are built. 2.6's bounded all-reduce scratch is not used on Windows, where the collectives run through Brilliance's host-memory path. libv20 and libcdna (kernel libraries for gfx906 and gfx908) are not built for this package |
| New in Radiance 2.12: MiniCPM5-15B-A2.5B MoE (`minicpm5moe`), `prefix-cache-ttl-stop`, `prefill-tail-64`, `park: weights`, an image model's `edit-lora` | Built, not run on Windows cards; no Windows profile uses them. `pinned-numa-policy` has no effect on Windows |
| Linux `scripts/` (measurement, traces, Docker) | Not ported; `win/tools` has the Windows tools (serve, stop, reload, soak, package check, stacks) |
| gfx1200 (Radeon RX 9060 series) | Preview, in the one package: `win\setup.ps1` sets up the device libraries of both gfx1201 and gfx1200 by default and every GPU module is built for both (`-GpuTarget gfx1201` or `win\build.ps1 -GpuTargets gfx1201` makes a one-chip developer build, which `win\package.ps1` refuses). Community-tested on an RX 9060 XT (the released 0.4.5 package passed the validation kit, [#20](https://github.com/adamczhang/Brilliance/issues/20), and 2026.12.18-r2 passed it with `qwen4-35b-1card-16g` included, [#47](https://github.com/adamczhang/Brilliance/issues/47)); not run by the maintainers |
| gfx1100 (RX 7900 series) | Source only. Run `win\setup.ps1 -GpuTarget gfx1100` and build HIP in a clean checkout. The ZIP and bundled RDNA4 patches target gfx1201 and gfx1200 only. |
| Other GPU architectures | No Windows build support |

## Known issues

- **RX 9070 XT and Qwen4.** Avoid loading `qwen4-35b-1card-16g` on this card.
  [#39](https://github.com/adamczhang/Brilliance/issues/39) reports a Windows
  blue screen during startup. [#38](https://github.com/adamczhang/Brilliance/issues/38)
  reports a separate failure after sustained use with images and text.
  Neither has a verified fix. Please share existing redacted diagnostics only.
- **TP2 checkpoint restore.** [#37](https://github.com/adamczhang/Brilliance/issues/37)
  reported one fatal restore after a long Qwen4 conversation on 2026.12.13.
  A run at the reporter's settings, with conversations past 720K tokens, found
  no fault, so the issue is closed. If it happens again, reopen #37 and attach
  the full server log. Startup and copy diagnostics now record more detail.

Desktop App Preview 3 does not support MCP URL-mode elicitation. Scheduled execution for keyed providers
was exercised with a stand-in. Live keyed schedules with Windows Credential Manager are unverified.
Automation verified the tray menu, reopening the same app process and Quit. A physical mouse click on
the Explorer tray icon is untested. See the [Desktop guide](DASHBOARD.md) for the supported workflows.

This table tracks Windows support limits and the checks that could change them. **Open** means a
known issue or pending verification. **Preview** means the feature runs within the documented
scope and wider qualification is pending. **Not supported** marks a current boundary. **Explained**
means a measured characteristic or numeric tolerance, not an open defect.

| Issue or limit | Owner | Evidence | Status | Next check |
|---|---|---|---|---|
| 1. Flash-Next host-memory writes can be lost. Keep resend enabled. | GPU collectives | [Issue 1 notes](#evidence-notes-for-numbered-issues) | open | Trace the origin of a lost write and verify resend and bounded failure on the exact wire and wht6. |
| 2. HIP virtual memory is on by default with exactly one visible device and off with more. Multi-card fleets need explicit per-model GPU budgets. | Windows HIP and fleet | [Issue 2 notes](#evidence-notes-for-numbered-issues) | open | Check the next HIP runtime for sparse commits, budget enforcement and repeated fleet switching with several visible devices. |
| 3. Windows caps pinned memory by visible device count. DeepSeek TP2 also requires at least 6 GiB of available host memory at its projected peak. | Windows memory placement | [Issue 3 notes](#evidence-notes-for-numbered-issues), [DeepSeek profile settings](#deepseek-v41-flash-1214-iqr-v4-u2fast) | open | Verify preallocation refusals at both guards and the layout chosen within them. |
| 4. The GPU package requires explicit `-Cpu` to serve without a usable card. MiniCPM5-2B IQ8R passed a CPU first-run request with drafting off. | Windows launcher and packaging | [Issue 4 notes](#evidence-notes-for-numbered-issues), [Qualification evidence](#qualification-evidence) | preview | Check no-card refusal on a CPU-only Windows host, then repeat the local first run and exercise the text and tool APIs with `-Cpu`. |
| 5. At temperature 0, drafting can change an answer's wording (not its correctness) against `-Draft off` on some models, and an adaptive draft window can change it from run to run. `BRILLIANCE_EXACT_VERIFY=1` makes Hy4-flash m410 and Flash-Next match; it covers only selected layers. | Speculative decoding | [Issue 5 notes](#evidence-notes-for-numbered-issues) | open | Find the layers that still part on ERNIE, Qwen4, Qwen3.8-27B, Inkling, Ling EXL3 and Hy4 m300 with exact verify on, and compare long prompts. |
| 6. Dashboard load and power require AMD ADL. | Windows dashboard | [Issue 6 notes](#evidence-notes-for-numbered-issues), [Dashboard behavior](#upstream-features) | open | Check packaged browser display with ADL available and unavailable. |
| 7. Some archive and console tools cannot handle paths outside the active code page. | Windows packaging | [Issue 7 notes](#evidence-notes-for-numbered-issues) | open | Repeat unpack, configure and serve from a Unicode path with the documented ZIP tool. |
| The first server start after unpacking a new release can wait two to three minutes on a busy machine with nothing new in the log, when Windows Security's cloud-delivered protection is on (the default): Defender uploads each new plugin DLL for a cloud verdict (event 2050 in `Microsoft-Windows-Windows Defender/Operational`) and holds the load until it answers. In the 2026.12.14 release walkthrough the first start showed nothing new for about 142 s, with a build and a test suite running beside it, and was ready at 155 s; a later start of the same files was ready in 4.8 s. It happens once per unpacked copy (each release or update). After 20 s with nothing new, `serve.ps1` in a console prints `serve: Windows Security is checking the new files. This happens once after unpacking and can take a few minutes.`, and Desktop shows the same line under **Starting the model**; a later start never shows it, because `user\first-start.txt` records the copy once its first start is ready. Neither shows it in a log, a redirected output or a service. If such a start is still silent at 120 s, the engine's startup report says that Windows Security is still checking the new files and that the start can take a few more minutes, instead of asking for a report; on every other start that report is unchanged. Wait for it rather than stopping the server. | Windows packaging | [Known limits](PREVIEW.md#known-limits) | explained | Check whether signing the plugin DLLs, or a smaller set of new DLLs, shortens the first start. |
| 8. Flash-Next output can vary with shared steps and prefix-cache state. | Model numerics | [Issue 8 notes](#evidence-notes-for-numbered-issues) | open | Retain fixed batch and cache comparisons and replay a client workflow with background requests. |
| 9. Fleet startup warm-up can leave both members of an exclusive group resident. | Fleet scheduler | [Issue 9 notes](#evidence-notes-for-numbered-issues) | open | Reproduce request admission during a partner's warm-up and verify single residency if the scheduler changes. |
| 10. The MiniCPM5-2B IQ8R DSpark drafter is unavailable on CPU kernels. | CPU kernels | [Issue 10 notes](#evidence-notes-for-numbered-issues), [Qualification evidence](#qualification-evidence) | not supported | Verify the missing int8 norm and a CPU launch with drafting enabled once the kernel is implemented. |
| 11. Saturating the host's logical processors can sharply slow decoding. | Runtime performance | [Issue 11 notes](#evidence-notes-for-numbered-issues) | open | Repeat a controlled decode comparison with and without CPU headroom after scheduler changes. |
| 12. Flash-Next TP4 stops are bounded without CPU load beside them: idle, mid-decode, and mid-prefill, both when the request finishes inside the drain and when the drain runs out and ends it. A stop while a large build runs beside the server is untested. | Windows shutdown and HIP | [Observed hard lock and the four-card stop checks](#evidence-notes-for-numbered-issues); [the stop contract](#stopping-a-multi-card-server) and its stop journal | preview | Repeat the mid-prefill stops, including one whose drain runs out, with a large build running beside the server and the stop journal on. Until then, don't stop a four-card server mid-prefill while a large build runs. |
| 13. Some Qwen-Image 2.1 edits produce colour noise. | Image pipeline | [Issue 13 notes](#evidence-notes-for-numbered-issues) | open | Compare the affected seeds, sizes and prompts with the same container upstream on Linux and retain a regression fixture. |
| 14. Historical DeepSeek-V4.1-Flash-1017 result only. TP2 matched TP4 in distribution within a measured numeric tolerance (median KL 0.017 at confident positions); greedy text can differ token by token across layouts. This comparison does not establish parity for 1214. | DeepSeek graph and collectives | [Issue 14 notes](#evidence-notes-for-numbered-issues) | explained | Keep the five-layer TP2/TP4 collective and routing regression fixture in the host test suite. |
| Flash-Next long-run stability is unproven on the current profiles. No multi-hour soak covers the current TP2 or TP4 settings. | Windows runtime qualification | [Flash-Next profile coverage and earlier TP4 soak](#models-and-card-counts) | open | Run multi-hour checks for the current settings before claiming long-run stability. |
| In 0.3.2, four-card Flash-Next prefill of long prompts was slower than in 0.3.1: on `flashnext-4card`, about 5% at 8K tokens and 9-11% at 16K-128K. A Radiance 2.3 change sent the weighted four-card reductions of the pipelined prefill over the plain 16-bit host wire instead of the coded one. Fixed in 0.3.3: they take the coded wire again, with identical output, and four-card prefill is back at 0.3.1's level (about 5,900 tok/s at 16K and 6,050 at 32K). Decode, prompts up to 2K tokens and two-card prefill were not affected. | Runtime performance | [Model and card coverage](#models-and-card-counts) | explained | Fixed in 0.3.3; the release's four-card speed check measures prefill against 0.3.1's. |
| Desktop apps that use a serving card can stop `flashnext-4card` from starting: its plan leaves about 445 MiB of VRAM a card, and a browser or editor on an R9700 can take more. Set such apps to Power saving in Windows Settings > System > Display > Graphics so they use another GPU, and restart them before starting four cards. The startup log lists the VRAM other programs hold on each serving card (program, process id, MiB); if they take more while the server loads and that leaves a card short, startup stops with an error naming each one and the reserve that would leave it room, instead of failing later on an allocation. With several cards the error names that card's own `memory.card-headroom-mib` entry (`{CARD: MiB}`), so the busy card keeps more free while the others keep their reserve and, under `expert_tiered`, spend the difference on resident experts. A refused host admission (`host admission (...): refused`) also lists, per serving card, the other programs holding VRAM. That check counts host memory, not VRAM, so the list is context: their VRAM can push more experts into host memory. | Windows memory placement | [Model and card coverage](#models-and-card-counts), [Other programs on a serving card](PREVIEW.md#known-limits) | open | Check the report and the refusal on a card with a desktop app holding VRAM (a small model, one card) |
| In 0.3.0, `ngram-placement: auto` on one card could pin Flash-Next's 47.7 GiB n-gram table on top of its expert pool, leaving about 4 GiB of host memory spare; when other processes then took memory, the next GPU call could hang instead of failing (issue 3). Now `auto` keeps at least 6 GiB free beside a RAM copy and checks again just before pinning, reads a table larger than a quarter of RAM from the file (prefetched) on Windows, and the backend refuses any pin larger than the RAM available at that moment. The one-card Flash-Next profiles keep `ngram-placement: disk`. | Windows n-gram placement | [Issue 3 notes](#evidence-notes-for-numbered-issues) | explained | Checked on one card: auto chose the file, and 55.9 GiB stayed available while serving |
| Changlang1's u21 ERNIE-5.5 container does not start on four cards in one process. Twice on the test machine (2026-12-12, four cards, the bus-32 layout), after every rank had loaded its weights, the third rank's startup thread waited inside the HIP runtime while creating a stream (`hipStreamCreateWithFlags`) and never returned, and Ctrl-Break did not stop the process. No four-card u21 profile ships; `ernie55-u21-2card` is the supported layout. The other four-card ERNIE profiles are unaffected (`ernie55-4card-iq3rs-ppc-dspark` passed the same day). | ERNIE-5.5 four-card startup | [u21 notes](#ernie-55-flash-preview-changlang1s-u21) | open | Repeat the start with the HIP runtime log on, and try the u21 container one process a card |
| In 0.4.1 the ERNIE-5.5 profiles stop at start when the models are not under `D:\models\hf`. The server says `--override-chat-template ...: cannot read the file`. Each profile's `override-chat-template:` names `D:/models/hf/<owner>/<repo>/ernie55-chat-template.jinja`. `-Fetch` fetched only the container for the two IQ3R-S profiles, and nothing looked for the template anywhere else. | Windows launcher and profiles | [`# brilliance-fetch-template:`](https://github.com/adamczhang/Brilliance/blob/main/REFERENCE.md#profile-comment-lines); `win/tests/fetch_launch_test.ps1` | open | Fixed in 0.4.2: `-Fetch` fetches the template, and a copy beside the model is used. In 0.4.1, put `ernie55-chat-template.jinja` from the model's repository next to the `.rad` and point `override-chat-template:` at it, or keep the models under `D:\models\hf`. |
| Windows service runs as LocalSystem and is a preview. | Windows service lifecycle | [Preview verification and gaps](SERVICE.md#qualification-in-an-elevated-powershell) | preview | Verify elevated SCM install, key ACLs, readiness, stop and detachment, boot and preshutdown, reinstall and one-restart recovery. |
| Distribution basis for the complete AMD Windows HIP runtime DLL remains unresolved. | Windows runtime packaging | [Runtime inventory and terms](https://github.com/adamczhang/Brilliance/blob/main/win/licenses/THIRD-PARTY.md#amds-windows-hip-distribution-terms), [AMD's Windows build record](https://github.com/ROCm/TheRock/blob/b324869fb3116353ac7eec5e6926aa3d452ac987/docs/development/windows_support.md#building-clr-from-partial-sources) | open | Document terms covering the exact binary and its linked archives, or qualify a runtime with documented distribution terms. |
| LAN policy | HTTP authentication and dashboard | [The network policy](PREVIEW.md#serving-on-the-network-as-a-service-and-reloading); `win/tools/lan-matrix.ps1` (316 cells, key off and on, on the package) | open | Fixed: without the key, `/health` and `/ping` answer the status alone on a keyed server, a keyless server shows a load failure's reason only to the operator on the machine, and a bare `/ping` on a multi-model profile answers as `/health`. `/ping?model=NAME` reports that model's state as `/health?model=NAME` does and never loads it (`ping-state`). Rerun the matrix on the release package. |
| The Sandbox fleet is preview. Switching to LTX on one card produced a VRAM-admission 503. LTX worked when loaded first in a fresh Sandbox. | Fleet scheduler and dashboard | [Qualification evidence](#qualification-evidence), [Sandbox profile](PREVIEW.md#the-profiles) | preview | Repeat the one-card sequence with VRAM readings before LTX admission. Exercise the browser workflows, multi-card entries and reload from the package. |
| Cancelling an active MiniCPM5-2B IQ8R decode on one card is unverified. The local first run and tested text and tool APIs are qualified. | Model qualification | [Qualification evidence](#qualification-evidence) | open | Disconnect a streaming client while generation is still active, confirm the engine records an abort and verify that the next request succeeds. |
| LTX-2.5 videos are at most 161 frames (6.7 s) on Windows, as in 0.3.0. Upstream Radiance now allows 321 (13.4 s), but the activation arena is sized from that ceiling, and at 321 frames it does not fit beside LTX-2.5 on one 32 GB card, so the Windows build keeps the lower ceiling and `ltx-2.5-1card` starts as before. | Video generation | [Video generation](#upstream-features) | explained | Raise it when the arena is sized per request, or for a card with more memory. |
| AMD AMF encoding, encoder fallback and refusal with neither encoder available are unverified in the RC4 LTX qualification. Standalone one-card jobs are qualified with Windows Media Foundation H.264. | Video pipeline and packaging | [Qualification evidence](#qualification-evidence), [Video feature checks](#upstream-features) | open | Run the one-card jobs with `h264_amf` selected, then verify the default fallback to `h264_mf` and clean refusal when both encoders are unavailable. |
| DeepSeek-V4.1-Flash-1214 serves one 32K session. The recommended TP4 profile verifies three DSpark drafts for greedy requests and one to five with sampling. The recommended TP2 profile keeps drafting off. | DeepSeek model qualification | [DeepSeek profile settings](#deepseek-v41-flash-1214-iqr-v4-u2fast) | preview | Verify same-container parity, cancellation, stop, admission and queue behavior within the one-request limit. |
| DeepSeek TP2 dry planning has a separate verification gap. | Windows launcher and DeepSeek placement | [DeepSeek memory placement contract](https://github.com/adamczhang/Brilliance/blob/main/arch/deepseek41/CONTRACT.md) | open | Check that `--plan-only` prints the complete plan and guard verdict or gives a specific refusal without loading the model. |
| Flash-Next's lossy `tp-wire: wht6` (set by hand; no shipped profile uses it) and the opt-in two-card pipelining apply to eligible prefill steps only. | GPU collectives and model qualification | [Wire and pipeline checks](#models-and-card-counts) | preview | Repeat the parity and fault-recovery probes on eligible steps and qualify a full serving profile. |
| Flash-Next layouts at TP3 and TP8 have no Windows run evidence. (One card, `flashnext-1card`, is a preview since 0.3.2.) | Tensor parallel qualification | [Model and card coverage](#models-and-card-counts), [Tensor parallel coverage](#upstream-features) | open | Check admission within the applicable pin and VRAM budgets, then verify serving and stopping at each claimed card count. |
| Flash-Next on one card does not speed up with more requests: about 56 tok/s in all with one request or four, with about 42 GiB of experts read over PCIe from the host pool at every step. Prefill is slow for the same reason, and the 1 GiB prefix cache holds about 75K tokens, less than one full 200K conversation. It needs about 80 GiB of free host memory. | Model qualification | [Model and card coverage](#models-and-card-counts) | preview | Soak, a stop under load and concurrency qualification; use two or four cards where available. |
| Context and concurrency limits share a single KV budget. Flash-Next TP2 has room for about one full-length context. | KV cache and admission | [Context and slot measurements](#context-slots-and-the-kv-cache) | open | Verify startup cache totals, one maximum-length request and admission under mixed prompt lengths. |
| The GPU package targets gfx1201 and gfx1200 only. | Windows build and HIP | [Windows GPU coverage](PREVIEW.md#before-you-start-your-hardware) | not supported | Qualify a package built for any additional advertised GPU target, including device kernels and model serving. |
| The packaged workflow requires Windows 11. | Windows packaging and qualification | [Runtime requirements](PREVIEW.md#before-you-start-your-hardware) | not supported | Verify install, launch and shutdown on any additional Windows version before listing it. |
| The maintainers have not run a Radeon RX 9070 or driver versions beyond the tested Adrenalin version. One RX 9070 XT passed the validation kit with 2026.12.20 ([#51](https://github.com/adamczhang/Brilliance/issues/51)). | Windows hardware qualification | [Tested hardware and driver](PREVIEW.md#before-you-start-your-hardware) | open | Repeat first run and stop on an RX 9070 with a model that fits and on each newly claimed driver. |
| Peer-to-peer and the upstream P2P-only two-card collectives are unavailable on Windows. | Windows HIP and collectives | [Transport and collective support](#upstream-features) | not supported | Validate peer-access capability, direct transfers and collective parity before enabling those paths. |
| Linux AQL launch optimizations are unavailable on the native HIP backend. | Windows HIP | [Backend capability comparison](#upstream-features) | not supported | Verify equivalent native HIP paths and compare output and decode performance before claiming parity. |
| Automatic process exit on a stall (`scheduler.stuck-exit`) is unavailable on Windows. Stall status depends on a blocked host wait. | Windows stall watch and lifecycle | [Hang detection behavior](#upstream-features) | not supported | Verify real-hang detection and bounded shutdown or recovery before enabling automatic exit. |
| Shared n-gram RAM placement has device tests. Windows disk placement uses mapped reads, and warming skips when headroom is low. | Windows n-gram placement | [Placement, headroom and warm measurements](#upstream-features) | open | Check a shared-table run end to end and verify skip behavior and output parity across warm and cold starts. |
| Speech synthesis and music generation are unavailable. | Windows audio generation | [Endpoint refusals](#upstream-features) | not supported | Qualify the audio route and its streaming behavior with supported speech and music models. |
| JPEG XL input is unavailable in the bundled FFmpeg build. H.264 decoding carries no patent licence from the package. | Media packaging | [Input coverage](#upstream-features), [H.264 component record](https://github.com/adamczhang/Brilliance/blob/main/win/licenses/THIRD-PARTY.md#h264) | not supported | Qualify a JPEG XL-enabled build before advertising it and verify that package notices match the H.264 components. |
| Image generation returns base64 rather than URLs. SDXL edits are unavailable. | Image API | [Image format and endpoint checks](#upstream-features) | not supported | Exercise URL responses or SDXL editing end to end before advertising either feature. |
| Media inputs and APIs depend on the loaded model. Gemma 4 31B and Qwen3.6-35B refuse audio. | Model capability checks | [Per-model coverage](#models-and-card-counts), [Endpoint behavior](#upstream-features) | not supported | Verify the declared input modalities, successful requests and clean refusals for each profile offering media. |
| Qwen3.6 can repeat a required tool call unless parallel calls are disabled. | Tool calling and model templates | [Qwen3.6 profile checks](#models-and-card-counts) | open | Retain required-tool regression coverage for both parallel calls and single-call requests. |
| Grammar and infill coverage is limited. Qwen3.8 chat refuses GBNF, regex is unavailable, and infill needs model tokens and can expose a separator. | Structured output and completion APIs | [Grammar and infill checks](#upstream-features) | open | Validate supported formats, chat-template refusal and fill-in-the-middle end markers on the claimed models. |
| EmbeddingGemma refuses inputs over 8,192 tokens. Nemotron rerank refuses pairs over 32,768 tokens. | Embeddings and rerank | [Endpoint limits](#upstream-features) | not supported | Verify boundary acceptance and over-limit refusal for each advertised model and input type. |
| Drafting options vary by model. Flash-Next, Inkling 2, Gemma 4 and Hy4-flash apply runtime control vectors. Flash-Next's and Inkling 2's were checked on Windows, and Gemma 4's steering is unchecked because no Gemma 4 vector ships. Hy4 serves static Project and Add. | Architecture plugins | [Drafting and control-vector checks](#upstream-features), [Hy4 profiles](#hy4-flash-exl3-v3-m300-and-m410) | preview | Qualify each advertised option on the supported profiles and exercise startup refusals on other models. |
| A separate drafter file (`draft-model:`) serves only a container `rad-drafter` wrote for that model, Mistral Medium 3.5's EAGLE head being the one shipped; other drafters are merged into the model's container at conversion. A `draft-model:` file that is not there is refused at load in one line; `serve.ps1` warns first and asks whether to download it or serve without it. | Speculative decoding and configuration | [Settings reference](https://github.com/adamczhang/Brilliance/blob/main/REFERENCE.md#speculative-decoding-drafting) | open | Exercise the load-time refusal of a missing drafter file on a card. |
| Mistral Medium 3.5's pictures: the `[IMG_BREAK]` token is read from the Q4_K text row rather than the mmproj's bf16 copy, and the tower's attention (head size 104) runs a scalar path that is slow on very large pictures. | Picture pipeline | [Models and card counts](#models-and-card-counts) | open | Read `[IMG_BREAK]` from the mmproj's copy and give head size 104 a device attention kernel. |
| Mistral Medium 3.5 on four cards decodes about 22 tok/s plain: each token reads every weight, and the cards sit at their 240 W limit at -20% board power. mistral3 sums its 4-bit weights with fused multiply-adds by default, so its log-probabilities differ in the last bits from llama.cpp's and from builds before it (`RADIANCE_MISTRAL3_FMA=0` turns it off); the checked replies are unchanged. A reply cut by `max_tokens` in the middle of a character ends in U+FFFD (llama.cpp holds the partial character back), and tool-call arguments come back compactly re-serialized (equal once parsed). | Mistral 3 model and API | [Models and card counts](#models-and-card-counts) | open | Hold a partial UTF-8 character back at a length stop. |
| Runtime LoRA on rotated int8 and OpenBLAS-backed GPTQ conversion are unavailable. | Windows plugin and quantization builds | [LoRA and GPTQ build limits](#upstream-features) | not supported | Port and test the respective Windows builds, including adapter application and GPTQ parity. |
| Windows `rad-convert` is CPU-only and refuses `--gpus`. Export requires Python, with extra packages for LoRA folding. | Conversion and export tools | [Conversion and export coverage](#upstream-features) | not supported | Revalidate the packaged CPU conversion and export on a clean host. Qualify GPU conversion before making a GPU claim. |
| A repository ID with several containers is refused; choose one file. Failed transfers stop loading unless a complete existing copy can be used. | Model fetch and launcher | [Repository fetch and fallback rules](PREVIEW.md#known-limits) | open | Check cold fetch, interrupted resume, multi-container refusal, revision pinning and checksums for the DeepSeek 1214 model and template. |
| Legacy and incompatible containers need replacement or conversion. | Model loading and conversion | [Container and checkpoint compatibility](#find-your-model-file) | not supported | Exercise startup refusals and successful conversion or load for each newly advertised format. |
| Reload applies model changes. Changes to `server:` or `cards:` require a restart. | Fleet configuration | [Windows reload behavior](PREVIEW.md#serving-on-the-network-as-a-service-and-reloading) | not supported | Verify that model changes apply and that a rejected server or card change leaves the active configuration intact. |
| Plugin SDK requires a source build. Linux scripts and Docker tooling are outside the Windows package. | Windows packaging and SDK | [Package tooling coverage](#upstream-features) | not supported | Validate any newly shipped tools or SDK from a clean unpack before listing them as package features. |
| Sidecar LoRA, decision models and 3-D shape models have no Windows run evidence. Streaming KV has community evidence only (2026-12-08, [issue #14](https://github.com/adamczhang/Brilliance/issues/14#issuecomment-7506316132), not our qualification): stock 0.4.0, `kv-resident` 32768 (raised to 65664), `kv-host-tokens` 1600000, i8 KV; a 351,029-token prompt served end to end with no errors (TTFT 54.47 s). | Windows model qualification | [Upstream feature coverage on Windows](https://github.com/adamczhang/Brilliance/blob/main/README.md#feature-parity) | open | Run end-to-end fixtures for each feature before claiming Windows support. |
| Other upstream models and unlisted profile layouts or modalities are unqualified. | Windows model qualification | [Model coverage](#models-and-card-counts), [Container coverage](#find-your-model-file) | open | Check the exact container, profile, card count and modalities before extending support. |
| Fresh ZIP checks and named client round trips cover a limited host and client set. | Windows first-run and client integration | [Client setup record](PREVIEW.md#connecting-a-client), [Tested Windows configuration](PREVIEW.md#before-you-start-your-hardware) | open | Repeat first run, browser rendering and tool round trips with the release ZIP on a clean Windows host. |
| Published throughput describes the measured model, profile and hardware settings. | Runtime performance | [One-card measurements](PREVIEW.md#measured-on-qwen38-27b), [Multi-card profile evidence](#models-and-card-counts) | open | Repeat the fixed protocol on the release package with matched inputs, tuning and card links before extending any performance claim. |
| Startup reports PCIe speeds at card links; upstream bridge speeds can show `?`. | Windows hardware reporting | [PCIe reporting limit](PREVIEW.md#known-limits) | open | Check bridge readings against a known topology if Windows exposes that data. |
| Gated downloads and model usage or redistribution conditions depend on the individual model licence. | Model packaging and licence notices | [Model licence records and access conditions](PREVIEW.md#what-is-in-this-package) | open | Check the upstream licence and the package's notices and terms for each shipped profile. |
| One process a card serves on up to 8 cards, needs one card in common among several models, and does not yet carry `p2p: on` or a generator's LoRA adapters; it refuses them by name at start. | Process per card | [One process a card](#one-process-a-card-process-per-card) | preview | Run the prefix cache's host tier on the cards, then repeat the identity and stop checks. |
| Windows reads pinned host memory in place more slowly than Linux, so a model whose experts sit in a pinned host pool loses decode and prefill speed. DeepSeek 1017 on two cards, one process a card without the prefill stager: about 29.4 tok/s decode and 141 tok/s prefill at 2K, against about 38.7 and 420 on Linux. The cause is the pools' coherent memory type: with non-coherent pools the same profile reached about 35.7 and 413, with identical greedy text. That switch (`BRILLIANCE_PINNED_COHERENT=0`) is process-wide and not safe for pinned buffers the cards write. Since 0.4.0, `host-pool-noncoherent` (on by default) allocates only the expert pools non-coherent, on a static profile (`deterministic: true`) whose plan puts nothing on the drive tier or in the RAM store: nothing writes those pools after the load. Every buffer a card writes stays coherent, and dynamic profiles (Flash-Next) are unchanged. The startup log's `host pool:` line says which way each rank went. The prefill stager (`prefill-stage: on`, as in `ernie55-4card-ppc`) copies the pooled experts to the card for prefill and avoids most of the prefill loss. | Windows memory placement | [One process a card](#one-process-a-card-process-per-card), [DeepSeek measurements](#models-and-card-counts), [Settings reference](https://github.com/adamczhang/Brilliance/blob/main/REFERENCE.md) | open | Measure the speed with `host-pool-noncoherent` on against off. 0.4.0 checked its output and stability, not its speed: greedy text identical on and off on `deepseek41-2card`, `ernie55-4card-ppc`, `glm53-flash-4card-ppc` and `hy4-2card`, whose pools it splits, and a 46-minute `hy4-2card` soak with it on was clean. Dynamic profiles need a separate change. |
| The first Flash-Next start after a reboot, or after another big model's load has pushed its n-gram table out of Windows' file cache, decodes more slowly until the table is cached again: on `flashnext-2card` right after a boot, decode was about 43% slower at first, about a second more a request. DeepSeek-V4.1's Engram lookups show the same (about 29 ms a call cold, 2.4 ms warm). Later requests run at the warm speed. | Windows n-gram placement | [n-gram placement and warming](#upstream-features) | open | Measure `ngram-warm: true` on the first start after a reboot, and re-warm a table after another model's load. |
| The Sandbox's DeepSeek-V4.1 two-card entry is `deepseek41-2card-oneproc`, one process: the Sandbox carries one-process profiles only (a fleet is one radiance process; one process a card needs a supervisor and a process for each card). The desktop app can load `deepseek41-2card` itself. A client that called the Sandbox's two-card DeepSeek model `deepseek41-2card` needs the new name. | Fleet scheduler and dashboard | [Sandbox profile](PREVIEW.md#the-profiles) | preview | Carry one-process-a-card profiles in a fleet, then add them to the Sandbox. |
| A `--plan-only` start of a one-process-a-card profile with every GPU hidden (the host backend) starts its ranks, which refuse at declare and exit with status 1; one process refuses up front instead ("tp 2 needs 2 cards", status 2). Nothing is pinned or loaded either way. With the cards visible, plan-only reports as documented. | Process per card | [One process a card](#one-process-a-card-process-per-card) | open | Refuse a card count the backend cannot meet in the supervisor, before any rank starts. |
| HIP virtual memory with exactly one visible card (issue 2's default, used by model switching on one card) is not yet re-qualified on HIP 7.17, the runtime 0.3.4 ships (ROCm 10.2.0); its device tests last ran on HIP 7.16. | Windows HIP | [Issue 2 notes](#evidence-notes-for-numbered-issues) | open | Run the one-card device tests with virtual memory on, and a parking switch, on HIP 7.17. |
| Greedy text differs from 0.3.4 on several models, because of three upstream numeric changes. Two came in Radiance 2.5: (A) the IQR trellis prefill folds per-row scales exactly, and (B) the Gated DeltaNet RMS-norm rounds its bf16 output to nearest-even; they affect the Qwen3.5-family models (Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen3.8-Flash-Next) and the IQR trellis models (Hy4-flash, Inkling 2 Mini), and a build with both reverted matched 0.3.4 token for token. One came in 2.6: (C) with `deterministic` on, the IQR expert GEMM sums a multi-row step as a one-token step does (batch-invariant), which changes greedy text on the deterministic profiles: Hy4-flash, ERNIE-5.5, DeepSeek-V4.1 and GLM-5.3-Flash. Output stays fluent and repeats exactly. Unchanged from 0.3.4: Gemma 4, the embedding, rerank and picture models and LTX-2.5's video; MiniCPM5 too, except one long prompt that 2.6 tokenizes one token longer (a likely tokenizer change, not confirmed). | Model numerics (upstream) | [Brilliance 0.4.0 release notes](https://github.com/adamczhang/Brilliance/releases/tag/v0.4.0) | explained | Compare again after the next upstream update. |
| Qwen4-35B-A3B's decode and prefill can pick different tokens where two nearly tie: below 2,051 visible tokens its sparse attention keeps every key, but one-row decode and multi-row steps (prefill, a draft verify) use different kernels that sum in another order, as upstream documents for this model family. On the checked prompts prefill's first choice matched decode's at about 96-97% of positions (100% on Qwen3.8-27B). Greedy text with and without upstream's eager check is byte-identical. | Model numerics (upstream) | [Models and card counts](#models-and-card-counts) | explained | Compare the agreement tail against upstream on Linux. |
| Qwen4-35B-A3B is a preview. The recommended layouts handled text, tools, still images and video on R9700s. Under `draft-window: adaptive` (`qwen4-35b-1card-df2`, `qwen4-35b-2card-df2`, `qwen4-35b-1card-mtp`, `qwen4-35b-iq8r-df2-2card`) greedy text can vary between runs. `qwen4-35b-1card-df2-fixed` repeats exactly, including JSON-schema and tool replies. `qwen4-35b-iq8r-2card` and `qwen4-35b-iq4r-2card` keep 32 checkpoint slots (their containers' READMEs set 0, which reuses no prefix), and `qwen4-35b-iq8r-df2-2card` keeps the drafter's window in its slots. At two cards a repeated long prompt took 2,048 tokens from the cache on each. | Model qualification | [Models and card counts](#models-and-card-counts) | preview | Soak a one-card and a two-card profile. Check stops under load and extend picture coverage. |
| A two-card Qwen4-35B-A3B server's private bytes read both cards' VRAM plus about 5 GiB (HIP's virtual memory is off with more than one card, so Windows charges each VRAM allocation to the process's commit). It counts against the commit limit (RAM plus page file), not RAM: Available fell only 3.6-5.4 GiB at the start. | Windows HIP memory accounting | [Models and card counts](#models-and-card-counts) | explained | Re-measure if the page file is small or HIP's virtual memory changes. |
| On ROCm 10.2 (HIP 7.17), Hy4-flash on four cards is slower than in 0.3.3: on `hy4-4card-dfly-u4`, with the cards' links the same, 0.4.0's release check measured prefill from 8K to 64K tokens about 8-12% slower than 0.3.3, single-stream decode about 8% and eight requests about 12% slower (0.4.0 is level with or faster than 0.3.4 on every figure). A ROCm 10.1 build measured 0.3.3's figures in 0.3.4's check. Flash-Next on four cards is not affected. | Windows HIP runtime | [Brilliance 0.4.0 release notes](https://github.com/adamczhang/Brilliance/releases/tag/v0.4.0) | open | Measure again on the next ROCm release, or bisect the HIP runtime change. |
| Four-card speed depends on the slowest card's link: on the test machine one card on a riser runs at PCIe 5.0 x4 or 4.0 x4, and at 4.0 long-prompt prefill on `flashnext-4card` is about 19% lower and eight-request throughput about 16% lower. | Multi-card performance | [Brilliance 0.3.4 release notes](https://github.com/adamczhang/Brilliance/releases/tag/v0.3.4) | explained | Give each four-card figure with its link state. |
| Decode on Windows trails Linux on the same machine where experts are read from host memory: besides the pinned-memory reads, a per-step cost in Windows' launch path remains (DeepSeek-V4.1 two-card about 8% short, Hy4-flash two-card about 25%). | Windows HIP launch path | [Brilliance 0.3.4 release notes](https://github.com/adamczhang/Brilliance/releases/tag/v0.3.4) | open | Measure the launch path per step against Linux after each runtime change. |
| The test machine’s source variants of `ernie55-4card-ppc` and `glm53-flash-4card-ppc` keep about 1 GiB more free on every card, not only the fourth: in one process a card each process sees its card as card 0, so no per-card reserve can single one out. About 1 GiB of experts a card moves to the pinned pool. | One process a card | [Models and card counts](#models-and-card-counts) | open | A per-rank reserve needs an engine change. |
| `rad-tune`, upstream's kernel-tuning tool, is left out of the Windows package for now: Windows Defender's machine-learning heuristic reports the HIP build of Radiance 2.5.0's `rad-tune.exe` as `Trojan:Win32/Phonzy.A!ml` and quarantines it on unpack; a custom scan of the 2.6.0 build found nothing, but the tool stays out of 0.4.0. No profile, documented step or script uses it; a source build still installs it. | Windows packaging | [Brilliance 0.4.0 release notes](https://github.com/adamczhang/Brilliance/releases/tag/v0.4.0) | open | Check a later build of the tool against Defender before shipping it again. |
| Krea 2 Turbo (`krea2-turbo-1card`): with `n` above 1, the pictures differ from the same seeds made one at a time (Krea's pictures depend on how many are made together). Use `n: 1` for reproducible pictures. | Image pipeline | [Models and card counts](#models-and-card-counts) | explained | Compare the same seeds at `n: 1` and `n: 4` with the same container upstream on Linux, and keep a regression fixture of the `n: 1` pictures. |
| In a HIP source build, ctest's kbench replays (`kbench`, `kbench_moe` and the 30 `kbench_model_*`) skip (exit 77) when no card is visible, instead of failing on the host backend; with a card they run. With a card, upstream's four Flash-Next replays (`kbench_model_qwen3.8-next-flash-*`) fail 20 `hc_read` cases by 2-5%: the harness's reference decodes the weight to a tensor, while libref and libavx read the E4M3 planes and agree to three digits, and the cards use the same planes. | Source build tests | [Building from source](https://github.com/adamczhang/Brilliance#building-from-source) | explained | Upstream's harness reading the E4M3 planes as the engine does. |

### Evidence notes for numbered issues

1. **Flash-Next on two cards, with experts read from host memory, loses a write now and then.** In
   an all-reduce, a 64-byte write from one GPU to host memory is lost or misdirected. Where the
   write goes wrong is still open (below Brilliance's code).
   - **It is recovered.** The two-card host exchange of the exact wire acknowledges each block,
     and the writer re-sends a wrong one, so the step completes.
   - **`tp-wire: wht6`**, upstream's own two-card setting, is covered the same way: its two-card
     host collectives re-send a wrong block and stop loudly past the limit. The recommended safe
     profile uses the exact wire. The fastest profile opts into wht6.
   - **What it costs:** about 4% of single-stream decode and about 2% at 4 streams; prefill is
     unchanged. `BRILLIANCE_AR_RESEND=0` turns the resend off. On the exact wire the stop below
     stays; with `tp-wire: wht6` nothing is left to catch a lost write, and a request can hang.
     Keep the default.
   - **A block that cannot be recovered stops the server** within about 2 s (30 s for a missing
     flag). The process exits with status 70, its last line `radiance: fatal:` naming the fault.
     The preview configures SCM to restart the service after a first failure. Recovery from this
     exit remains unverified under SCM. A hang that leaves the process running never triggers
     recovery (see "Hang detection" above). `/stats` (`host_mailbox`) counts faults and resends
     per collective.
     During a long prompt's prefill the fault is noticed at the step that hit it, not only at the
     prompt's last step: the request fails with no token sent. A fault that only a cancelled
     request could have seen stops the server before the next request runs.
   - **The opt-in faster prefill** (`BRILLIANCE_TP2_PIPELINE=1`, "Models and card counts") sends
     its exchange through the same checked host collectives: a lost write is re-sent and one past
     the limit stops the server (status 70), on the exact wire and on wht6.
   - **The data slots use non-coherent memory** by default on two and four cards, for every
     model, which makes the fault rarer; the flags stay coherent. `BRILLIANCE_MAILBOX_MEM`
     overrides (`default` or `coherent` gives coherent slots).
   - **Four cards have the same protection:** the four-card host collectives (one-shot, gather
     and two-shot) check each block, re-send a wrong one and stop loudly past the limit;
     `BRILLIANCE_AR_RESEND=0` leaves only the stop. With every expert on the cards no real fault
     has been seen there. On Flash-Next at four cards the checks cost about 4% of single-stream
     decode, 4-5.5% at 4 and 8 streams, and 7-11% of prefill, against a build without them.
   - **The minute log line counts flag/ack re-stores,** control words re-sent when an
     acknowledgement is slow; they carry no data and are not resends. With the Flash-Next
     profiles' 6,144-token prefill steps the counts run higher: on four cards about six times
     the figure at 2,048-token steps (tens of thousands every five minutes under long prompts),
     on two cards about the same. This is harmless: a re-store never counts toward the stop.
2. **HIP virtual memory only with one card visible.** With exactly one device visible to the
   process it is on: the KV cache is elastic and a model that makes room is
   parked. Parking keeps no host copies (the backend has no host-backed mappings), so a parked
   model's weights are read from its container again and other memory goes to the disk tier
   where one is set. With more than one device visible (several cards, or a card and an
   integrated GPU, which `serve.ps1` hides unless told otherwise) it is off: the runtime commits a reservation's whole size at its first mapping
   (rocm-systems#13232). The KV cache is then sized whole at load, nothing is parked, and a
   switch reloads from the file. `BRILLIANCE_VMM=0` turns it off; `=1` forces it on and is not
   qualified with several devices.
   - **In a fleet of several models on more than one card, give each model `gpu-memory-mib`.**
     Without HIP virtual memory, the fleet's first claim for a model is final, and it is the
     model's floor, not its whole need. Qwen3.8-Flash-Next, its experts tiered to host memory,
     then does not fit them and fails to load with "out of memory"; alone it gets the whole
     card. Upstream documents the same: without virtual memory a card hosts one model with static
     pools. A two-model fleet on two cards, checked (repeated switching, queued
     requests, a pinned model's refusal):

     ```yaml
     models:
       fn:
         model: D:/models/hf/StillDeadcode/qwen3.8-next-flash-iqr-v4/qwen3.8-next-flash-iqr-v4.rad
         tp: 2
         max-num-seqs: 4
         max-model-len: 32768
         placement: expert_tiered
         host-pool-mib: 16384
         gpu-memory-mib: 30720     # 30 GiB a card
       q27:
         model: D:/models/hf/StillDeadcode/qwen3.8-27b-iqr-v4/qwen3.8-27b-iq8r-v4.rad
         tp: 2
         max-num-seqs: 4
         max-model-len: 32768
         gpu-memory-mib: 28672     # 28 GiB a card
     ```

     The two claims together exceed a card, so the fleet holds one model at a time and a switch
     unloads one and loads the other.
3. **The pin limit.** A process can pin about the shared-memory budget (half of RAM or more) divided
   by the cards it sees, less 2 GiB. The planner accounts for it and places what
   does not fit elsewhere. `BRILLIANCE_PIN_LIMIT_GIB` can only lower it: a value above that
   figure is capped at it, with a warning naming both, because past it a pin does not fail and
   the next GPU operation hangs instead. Separate processes each get their own
   budget: [one process a card](#one-process-a-card-process-per-card) lets each card's process pin
   up to its card's whole budget less 2 GiB.
4. **The GPU package without a card** serves on the CPU with `serve.ps1 <profile> -Cpu`. That
   applies what the CPU needs over the profile: the host backend with the HIP runtime never asked
   for a device (`BRILLIANCE_DEVICE=host`, with every card hidden from HIP as well), the CPU kernels
   (`kernels: libavx,libref`; the gfx1201 libraries cannot run on the CPU, and without the setting
   the model fails to declare: `rad_arch_declare returned invalid argument`) and no speculative
   decoding (known issue 10). Without `-Cpu`, `serve.ps1` refuses a start that would leave the
   server no card, so a failed card never turns into a CPU server unasked. Started without
   `serve.ps1`, the GPU package needs `kernels: libavx,libref` under `server:` and
   `HIP_VISIBLE_DEVICES=-1`: with a card visible and only the `kernels` setting, the GPU build
   refuses to start ("no device kernel"). The CPU package needs no setting.
5. **Drafting and greedy text.** At temperature 0, a profile that drafts (EAGLE, MTP, DFlash2,
   DFly2, DSpark) can word an answer differently from the same profile with `-Draft off`. The
   answers stay correct: on the checks below the counting prompt came out the same on every
   profile, the short arithmetic and fact answers were right both ways, and only the wording of
   longer prose parted, at a point where two tokens were close.
   - **Why:** a drafted step checks several tokens at once (up to eight rows), and the kernels for
     a wide step add their sums in a different order from a one-row decoding step. Most models
     absorb the last-bit difference. Some amplify it, so a token's log-probability moves by about
     0.05-0.5 nat, and where two tokens are close the other one wins (up to about 1 nat apart at
     the token where the texts part). At a fixed draft depth the result is deterministic: it is
     not a state or rollback error, and upstream documents the same.
   - **Checked 2026-12-13 on every recommended profile** (greedy counting and prose prompts, with
     log-probabilities, drafting on against `-Draft off`):
     - **The same text:** `mistral-medium-35-4card` (EAGLE), `ornith-1.5-9b-1card`,
       `ornith-1.5-35b-1card`, `ornith-1.5-122b-4card`, `nemotron-bolt-74b-2card`,
       `nemotron-bolt-e4b-i8g-1card`, `ling-sante-w4a8-4card` and
       `glm53-flash-4card-ppc-decode-mtp` (MTP: 186 tokens identical, log-probabilities included). The DeepSeek-V4.1-Flash-1017 profiles
       had no drafter. These checks predate 1214.
     - **The same text only with `BRILLIANCE_EXACT_VERIFY=1`:** `hy4-4card-m410` (DFly2),
       `flashnext-2card` and `flashnext-4card` (MTP); earlier also `hy4-4card-dfly-u4` (10 of 10
       answers, tool calls included). On Flash-Next, long prompts (about 28K and 57K tokens) still
       parted with it, and requests that share a step change plain decoding as much (known issue 8).
     - **Different text even with `BRILLIANCE_EXACT_VERIFY=1`:** `ernie55-2card-iqr` and
       `ernie55-4card-iq3rs-ppc-dspark` (DSpark, seven deep), `qwen4-35b-1card-df2`,
       `qwen4-35b-1card-df2-fixed` and `qwen4-35b-1card-16g` (DFlash2), `qwen27-preview` (DFlash2),
       `inkling2-mini-iqr-v4-1card` (DFlash2), `ling-sante-exl3-m300-2card` (MTP) and
       `hy4-2card-m300` (DFly2). `ernie55-2card-iqr`'s and Qwen4's drafted text was byte-identical to
       Brilliance 0.4.6's, so this is not new. The four-card ERNIE profile's earlier identity checks
       (2026-12-06) covered other settings: see the row "ERNIE-5.5's bundled DSpark drafter" under [Not supported and refused](#not-supported-and-refused).
   - **What `BRILLIANCE_EXACT_VERIFY=1` covers** (off by default): the IQR 5-bit row-scaled trellis
     layers, whose verify rows 5-8 then run as single-row decoding does, and short MoE gate/up
     batches in the decoding band (`libr4d` and the ERNIE plugin's copy). It does not touch
     attention, EXL3 or other expert formats, FP8 or int8 trunks, or other layers, so a model whose
     difference comes from there still parts. It costs decode speed: about 36-41% of DFlash2
     single-stream decode on Qwen3.8-27B IQ4R-L-V4, and 121 instead of 140 tok/s on
     `hy4-4card-dfly-u4` (drafting off: 87). Set it with `serve.ps1 -Env BRILLIANCE_EXACT_VERIFY=1`.
     A `draft-suffix` step is not covered either: with the switch on, some short Flash-Next probes
     still parted from the head-only run.
   - **Run to run:** with an adaptive draft window (`draft-window: adaptive`), the depth follows each
     request's acceptance, so the same greedy request sent again can come back worded differently.
     On `qwen4-35b-1card-df2` one prompt sent five times, and on `inkling2-mini-iqr-v4-1card` one
     sent six times, came back in more than one wording within one load. On `ernie55-2card-iqr` the first three answers to one prompt varied and
     later ones matched `-Draft off`; its `deterministic: true` fixes placement and does not prevent
     this. With a fixed window the drafted text repeats exactly, though it can still differ from
     `-Draft off`: `qwen4-35b-1card-df2-fixed` does, and so did a copy of `ernie55-2card-iqr` with
     `draft-window: fixed`.
   - **For repeatable text:** `-Draft off` gives plain decoding's text, the same every time (every
     profile above, at the cost of the drafter's speed-up). To keep drafting, use the `-fixed`
     variant where one ships (`qwen4-35b-1card-df2-fixed`), or `BRILLIANCE_EXACT_VERIFY=1` on the
     profiles listed as matching with it.
6. **The dashboard** reads card load and power only through the AMD driver's ADL. Windows' own GPU
   counters do not see HIP's work, so a card without ADL shows "not available on Windows" for them.
7. **Folder names outside the system code page.** `radiance.exe` and the package's scripts use
   UTF-8 throughout: the package was checked unpacked into, and serving from, a folder whose name
   has spaces and non-ASCII characters. Other tools (some archive and console tools) can still
   depend on the Windows version and the active code page. If one cannot unpack or reach such a
   folder, unpack with Explorer or another Unicode-capable ZIP tool.
8. **Flash-Next's output can change when requests share a step.** A request computed together with
   others in one step can get a slightly different next-token distribution than the same request
   sent alone, and identical requests in the same step can differ from each other, so sampled output
   varies more than the temperature alone explains. This is rounding, not wrong data: the expert
   kernel takes a shorter path for an expert's last one or two rows, and other kernels choose their
   shape from the step's size. Upstream Radiance documents the same for batched requests. Flash-Next
   magnifies these last-bit differences more than most models; Qwen3.8-27B is barely affected.
   Sending one request at a time removes the shared step, but not every difference: a long prompt
   sent a second time and resumed from the prefix cache is computed in different chunks, and on two
   cards two long greedy prompts (about 28K and 57K tokens) came back with different reasoning text
   and the same final answer. To compare outputs, compare requests sent alone from the same cache
   state. Clients that send side requests of their own (titles, summaries) change what shares a
   step.
9. **An `exclusive` group can end up with both models resident** when a request loads one while
   the start-up warm-up is still loading the other: a partner still loading is not yet counted.
   This is upstream's fleet, on every platform. For strict turns, set `scheduler: warm-up: false`.
10. **MiniCPM5-2B IQ8R on the CPU kernels needs its drafter off.** The container carries a DSpark
    drafter, and speculation is on by default. The CPU kernels have no form of the drafter's int8
    norm, so the model does not start: `no loaded kernel plugin declares op
    'rmsnorm_had_quant_i8g'`. `serve.ps1 -Cpu` turns speculation off for every model. Started
    without it, set `num-speculative-tokens: 0` in the model's block of the YAML file (the engine
    takes model settings from the YAML, not from command-line flags); the model then serves on the
    CPU with plain decoding,
    without the drafter's speed-up. Upstream's CPU kernels have the same gap. On a card the drafter
    runs.
11. **Leave CPUs free for the server.** Decoding needs only a few CPUs, but it needs them on time.
    With at least 8 of the machine's logical processors free, other work costs decode a few percent
    at most. When every logical processor is busy (a parallel build or test run with `-j` at the
    processor count or more), decode becomes 15-40 times slower, even though the server runs at
    Above Normal priority (`BRILLIANCE_PRIORITY`, the default). On a 32-thread machine, run builds
    and tests with `-j 24` or lower beside a serving card, or confine them to some cores (for
    example `start /affinity`, or a job object). `BRILLIANCE_PRIORITY=high` is available but was
    not measured against this. Never use realtime.
12. **Stopping `flashnext-4card`: bounded without CPU load beside it, untested beside a large
    build.** The server once hard-locked the four-card test machine: it was stopped with Ctrl-Break
    during the prefill of a prompt of about 120K tokens while a large build and its tests ran on the
    CPU; the display went black with the fans on, and a reset was needed. Windows left no crash
    dump, driver reset (TDR) or hardware error event. It was seen once and not reproduced. A stop
    could then leave a step issued by some ranks and not others; now every rank issues
    a released step or none does ("The rules the order keeps", below).
    - **Checked on four cards since that fix,** with the stop journal on and nothing else running on
      the machine: stops while idle, mid-decode, mid-prefill on prompts up to 200K tokens whose
      request finished inside the 30 s drain, and mid-prefill on a 250K-token prompt whose drain ran
      out, so the open request was ended while its prefill chunks were still being released. Every
      stop was bounded: each step within its bound, every rank leaving at the same step, every
      stream drained, memory returned, exit status 0, about 35 s at the longest, and no driver,
      hardware or error event.
    - **A request ended by a stop** whose drain ran out gets HTTP 429 `server_overloaded`: "this
      model is stopping or leaving its cards; send the request again". A request that finishes
      inside the drain gets its whole answer.
    - **Untested: a stop with a large build running beside the server,** the hard lock's
      condition. Until it is checked, don't stop a four-card server during a long prefill while a
      large build runs beside it: let the prefill finish first, or keep the CPU light (known issue
      11). To record where a stop gets to, set `BRILLIANCE_STOP_LOG` ("Stopping a multi-card
      server", below).
13. **Some Qwen-Image 2.1 edits come out burnt and noisy.** An edit (`/v1/images/edits`) at 1024 pixels
    wide can come out over-saturated and covered in colour noise for some seeds: at 1024x1024, seed 7
    of seeds 1-11 did, with two different prompts; the other ten were clean, and so was seed 7 at the
    default size (2048x2048) and at other sizes (one card). The decode, colour, VAE,
    cached conditioning and attention were each checked and are not the cause; whether upstream on
    Linux gives the same picture is not yet known. If an edit comes out burnt, retry with another
    seed.
14. **Historical 1017 result.** These figures do not describe the 1214 profiles.
    **DeepSeek-V4.1 on two cards matches four cards in distribution, within a measured numeric
    tolerance (explained).** The following results cover the earlier BF16 layouts with drafting off.
    They do not establish parity for the new FP8 DSpark profile. These measurements were taken with the one-process two-card profile
    (now `deepseek41-2card-oneproc`). The process-per-card `deepseek41-2card` gives the same greedy
    text as it on prompts that fit one 512-token prefill pass, and is not bit-identical on longer
    prompts: it prefills 2,048 tokens a pass, so they are summed in a different order (a
    1,547-token prompt diverged at its 42nd generated token, a near-tie).
    Across 96 teacher-forced positions, the median KL divergence at confident positions is 0.017
    and the top token agreed at 86, with two flips where default TP4 led by more than one nat
    (1.50 and 1.19 nats). Per-layer tracing of those two positions showed that the difference is
    expected bf16 rounding amplification across 40 layers, not a graph or collective defect:
    - Each rank rounds its attention output projection's partial sum to bf16 before the exact
      all-reduce (TP2 sums two rounded partials, TP4 four), producing a 0.31% RMS difference at
      layer 0 from bit-identical inputs. DeepSeek's fp8 (E4M3) round trips and near-tied expert
      choices (6th-versus-7th router score gaps down to 2e-4, with the first expert swap at layer
      3 or 4) amplify that one-ulp difference across the trunk.
    - Every all-reduce is within 0.5 bf16 ulp of the exact sum of the ranks' partials on every
      layer in both layouts, every router selection matches an exact f64 reference, and device
      kernels agree with the reference kernels through layer 2.
    - Regrouping two experts between ranks within the same card count changes only how the bf16
      partials are grouped, yet diverges just as much: TP4 with two experts regrouped flips both
      confident positions to TP2's tokens, and the TP2-versus-TP4 KL at the two worst flips (0.91
      and 0.35) stays within the spread of same-layout regroupings (up to 1.05 and 0.45).
    - **Guidance:** the checkpoint sets no sampling defaults of its own. Send `temperature` with
      each request, and expect greedy text to differ token by token between TP2 and TP4 just as it
      can between two TP4 layouts.

## One process a card (process-per-card)

Windows charges every GiB a process pins to every card the process sees, so one process at four
cards may pin only about a quarter of a card's shared-memory budget (about 22.9 GiB with 128 GB of
RAM), however much RAM is free ([known issue 3](#known-issues)). **Process per card** starts one
process for each card under a supervisor. Each process sees only its own card and may pin up to that
card's whole budget less 2 GiB, so a model whose experts do not fit the cards can keep many more of
them in pinned host memory, which the card reads in place, instead of ordinary RAM or the drive. The
model and its split stay the same. Greedy output can vary with prefill batch size.

**The server chooses.** You need no setting. With `process-per-card: auto`, the default, a model on
several cards runs in one process when that process may pin the host memory its settings ask for, and
in one process a card when it may not. `ernie55-4card-ppc` asks for 57 GiB at four cards, so it gets one
process a card.

- **What counts:** `host-pool-mib` and `prefix-cache-mib`, then the checkpoint snapshots and any table
  kept in RAM. For most profiles the settings settle it at once. If they come close to what one process
  may pin, the server first plans the model once, on the cards but with no weight loaded, and goes by
  that. This lengthens that start.
- **When the first answer is wrong:** the server has the exact figure before it pins anything. If one process
  cannot pin it, the same launch goes on with one process a card. The log says so in one line with both
  figures, and what the first process still holds of each card until you stop the server. The next start
  takes the right shape at once.
- **What it keeps:** the figures of a plan, in `%LOCALAPPDATA%\Brilliance\plans`, for later starts of the same
  profile, model, engine, server variables, installed RAM and cards. The log and `/server_info` give the
  plan's date. A kept plan never refuses a start: if the job finds no memory, the server plans afresh once and
  goes by that. Delete the folder to forget them all, or set `BRILLIANCE_PPC_PLANS=0` to ignore them. A model
  named by its repository keeps none.
- **When it stays in one process:** one card; a profile with a setting one process a card refuses (below); a
  machine where the split could pin no more; several models whose settings do not settle it.
- **What it can change for a profile of your own.** A multi-card profile that asked for more than one
  process may pin used to be refused, or to keep fewer checkpoint snapshots. It now starts one process a
  card, which uses more RAM (about 2 GiB for each card after the first, and the larger pool it asked for).
  `process-per-card: false` keeps it as it was.
- **To decide yourself:** `process-per-card: true` or `false` under `server:`, or for one start
  `.\serve.ps1 <profile> -Ppc` (`BRILLIANCE_PPC=1`; `BRILLIANCE_PPC=0` keeps one process).
- **To see it:** the start log and `/server_info` (`engine.process_per_card`) give the choice and why.

With one process a card, the supervisor never loads the GPU runtime. Rank 0 serves HTTP and writes the
server log; rank r writes `<log without .log>.rank<r>.log`. `-Bus` chooses the cards, and their order is the
ranks' order.

**Is it worth it for a profile?**

- `.\serve.ps1 <profile> -Check` also prints the machine report (`radiance --machine-report`):
  RAM, each card's shared-memory budget, what one process may pin at one, two and four cards, and
  how much a job of one process a card may pin in all.
- `.\serve.ps1 <profile> -Advise` plans the profile on the chosen cards both ways, without loading a
  weight, and prints each rank's experts by tier (card, pinned pool, RAM, drive), the pins against
  each limit, the host peak against the floor, and a recommendation: one process, one process a
  card, or one process a card after named changes (the `host-pool-mib` that pins every off-card
  expert, `expert-ram-mib: 0`, `weights-disk-tier: false`, and any setting it does not carry). The
  logs and figures go to `-AdviseDir`.
- It pays when a model's experts do not fit the cards and the pinned pool is what holds them back. A
  profile whose weights fit the cards, or that pins well under the one-process cap, gains little.

**Choose where routed experts live.** `server.process-per-card` selects a process layout.
It does not resize the model's pools. With `placement: expert_tiered`, set these keys under the
model. Pool sizes are totals in MiB across all ranks.

| Goal | Model settings |
|---|---|
| Keep every routed expert in VRAM or pinned host memory | Size `host-pool-mib` for the off-card experts. Set `weights-disk-tier: false` and `expert-ram-mib: 0`. A shortfall stops the load. |
| Stage overflow from ordinary RAM | Set `weights-disk-tier: true` and size `expert-ram-mib` for the overflow. Check that every rank reports zero drive bytes. |
| Allow reads from the model file | Use `weights-disk-tier: true`. Experts beyond both pools can come from the drive. Set `expert-ram-mib: 0` to skip the ordinary RAM store. |

The GPU reads pinned weights over PCIe. `expert-pin-top` instead protects a fraction of hot
experts in VRAM when using an expert profile. `deterministic: true` fixes placement for the run.
The n-gram table has its own placement, even when every routed expert fits.

Run `-Advise` after changing a pool. It compares admitted plans by file-backed bytes and then
by total unpinned expert bytes. Check each rank's `routed experts` line after loading. The RAM
store budget can be nonzero even when it holds no experts. Measure decode separately with the
same requests to compare speed.

DeepSeek 1214 V2 and both pruned NemoChonk Flash profiles use four card processes
and dynamic placement. Their pinned pools total 32 GiB for DeepSeek, 54 GiB for
Flash GPTQ and 52 GiB for Flash IQ3R-S. All three keep routed experts in VRAM
or pinned RAM. DeepSeek's lookup table
still reads from disk. The two-card DeepSeek 1214 profile also uses PPC, with a
40 GiB pinned pool, up to 24 GiB of ordinary RAM and file fallback.

With the same staged pools, switching process layouts changed median decode by less
than 0.3% on DeepSeek V2 and pruned Flash IQ3R-S. Using the larger pinned pools with fixed
placement roughly doubled decode. Moving experts by use raised median decode again,
to 62.71 and 63.07 tok/s respectively. Splitting each Flash expert across the four cards
then reached 83.60 tok/s. Larger batches and suffix drafting brought this to
84.66 tok/s. Moving experts can change greedy replies. These medians
use three uncached 5,000-token prompts, unlike the single prompt in the recommendations.

**Memory.** Each process may pin its own card's budget less 2 GiB. The whole job may pin at most its
job pin limit: `ppc-pin-limit-gib` under `server:` or `BRILLIANCE_PPC_PIN_LIMIT_GIB`, the lower of
the two. Either only lowers the default (the processes' caps added up, and the available RAM less the
floor and the processes' own allowances); a larger value is clamped with a warning. Before anything
is pinned, the job adds up every process's pools, RAM store and allowance (8 GiB for rank 0, 2 GiB
for each other) and refuses to start if that peak would leave less than 6 GiB of RAM available
(`BRILLIANCE_PPC_RAM_FLOOR_GIB` can raise the floor), naming the largest `host-pool-mib` that fits.
The same limit holds while it serves: a pin past it is refused like one past a process's own cap.

**Windows commit.** A four-card load can fit in physical RAM and still hit
the system commit limit. Check **Task Manager → Performance → Memory → Committed**
and the log's `planned Windows commit`. See [page file sizing and error 1455](MEMORY.md#windows-commit-and-the-page-file)
and [Flash startup and picture follow-ups](../docs/NEMOCHONK.md#flash-startup-and-picture-follow-ups).

What can be pinned, by RAM (Windows' budget rule; the machine report gives the real figures):

| RAM | One process at four cards | One process a card, the job in all |
|---|---|---|
| 64 GB | about 10 GiB | about 44 GiB |
| 96 GB | about 17 GiB | about 76 GiB |
| 128 GB | about 23 GiB | about 106 GiB |
| 256 GB | about 49 GiB | about 236 GiB |

- With one process a card the total is set by RAM, not by the cards: about RAM less 14 GiB for
  Windows, less the 6 GiB floor, less what the server keeps in ordinary RAM.
- At two cards one process already gets half the budget (about 48 GiB with 128 GB), so the gain is
  largest at four cards. With 32 GB there is little to pin either way.

**What it refuses.** Each is refused at start, by name, with what to change:

- `p2p: on`: a card's process cannot reach another card's memory. `auto` and `off` work.
- LoRA adapters on an image, video or audio model.
- Several models that share no card, or a model with more `cards` than its `tp` (see below).
- `BRILLIANCE_MAILBOX_SECTIONS=0`, and the pipeline profiles (`pp2tp2`), which split the cards their own way.

A model takes up to 8 cards. The Sandbox does not include these profiles: it is one process that sees every
card, and their pinned pools are larger than one such process may pin.

**Image, audio, video, embedding, reranking and readout models** serve as in one process. Each process
of a generating model pins a staging buffer of its own. `tp-wire: wht6` is carried too. The four-card checks covered still images on DeepSeek V2 and pruned Flash.
Other model classes need their own hardware checks.

**Pictures, adapters and scores.** Pictures, video and audio, LoRA adapters, control vectors, decision
models, an n-gram table in RAM or on the card, and the KL, calibration and diagnose modes work as in one
process. Each process keeps its own copy of the vision tower, which for Flash-Next with Looper pins about
2.5 GiB more for each card after the first. `--autodiagnose` checks the first card's operations only. The two-card Qwen4 PPC checks covered pictures and timed video.
The host checks for other features do not establish hardware coverage.

**Several models in one file.** They load, unload and reload as in one process, and the rank processes
stay up between loads. Two limits remain, refused by name: give each model exactly as many `cards` as
its `tp`, and let all models share at least one card. A reload that needs a card the job did not start
with asks for a restart. Checked with small test models on the CPU only, not yet on cards.

**A model named by its Hugging Face repository** is checked and downloaded once, before the rank processes
start. If that fails, the message names the repository and no rank starts.

**On the CPU.** `serve.ps1 -Cpu` has no cards to divide, so it serves in one process and says so.

**Drafting and per-card settings.** Every way to draft serves as in one process: the model's own drafter,
tree drafters, draft coupling with each verify, `draft-suffix` and prompt lookup (`spec-ngram`), beside a
drafter or alone. `cards` and `card-headroom-mib` keep the numbers one process uses; each process applies
its own card's reserve and logs it. Tree drafters, prompt lookup and coupling outside DeepSeek are checked
with small test models on the CPU only, not yet on cards.

**Stopping and faults.**

- Stop it as any server: Ctrl-Break with `tools\stop-server.ps1` and the supervisor's process id
  (`tools\serve-bg.ps1 -Ppc` prints it), Ctrl-C or Ctrl-Break at its console, or the service's stop.
  Rank 0 drains as one process does (up to `drain-timeout`, 30 s), then tells the other ranks to stop,
  and every process leaves. On `ernie55-4card-ppc`: about 8 s mid-prefill, about 33 s mid-decode (the
  drain) and about 3 s idle.
- When a rank fails, the job is aborted: every rank sees it, the supervisor logs the fault naming the
  rank and the step ("rank 2 failed at step 200: ..."), and the job ends within seconds with exit
  code 1 (about 3 s on the test machine, `ernie55-4card-ppc` under load).
- A rank still running 40 s after the job's stop or abort (`BRILLIANCE_PPC_STOP_GRACE_MS`,
  `BRILLIANCE_PPC_ABORT_GRACE_MS`) has its stacks saved (`brl-stacks`, to
  `<log base>.rank<r>.stacks.txt`) and is then ended by the supervisor (exit code 3), which prints
  what to check: the cards' power and clock settings, `device_test` on that card, and a reboot
  before measuring anything if either looks off. This holds for every model and every launcher.
  Set `BRILLIANCE_PPC_LAST_RESORT=off` before the start to have the rank reported and left running
  instead, with its card held. A rank whose job has been aborted, or whose supervisor has gone,
  saves its stacks and ends itself after 45 s (`BRILLIANCE_PPC_EXIT_GRACE_MS`).
- Nothing else ends a process on the cards. Never end one from Task Manager.

**Measured on the test machine** (on 0.3.4, ERNIE-5.5-Flash-Preview on four cards, a fresh boot;
indications from one client's timings, not benchmarks):

| Profile | Decode, tok/s | Prefill at 2K / 8K, tok/s |
|---|---|---|
| `ernie55-4card` (one process, `prefill-stage: on`) | 18.5 | 753 / 761 |
| `ernie55-4card` with `prefill-stage` off | 18.6 | 465 / 469 |
| `ernie55-4card-ppc` (`prefill-stage: on`) | 26.8 | 1,050 / 1,027 |
| `ernie55-4card-ppc` with `prefill-stage` off | 27.5 | 347 / 353 |

`ernie55-4card-ppc` pins every off-card expert: a decode step reads the few it routes to in place,
so decode gains, and a prompt step of more than 1,024 tokens, which touches nearly all of them,
copies each layer's pinned experts to the card ahead of the layer (`prefill-stage: on`, with output
bit-identical to reading them in place). Without the stager its prefill was a quarter slower than
one process's. A `--plan-only`
start of a process-per-card job ends "plan-only: every rank planned
and stopped before loading", exit code 0, when its plan is admitted.

**Historical DeepSeek 1017 measurements on two cards** (ROCm 10.2, buses 3 and 9, a fresh boot; one client's
timings, two passes each, not benchmarks):

| Profile | Decode, tok/s | Prefill at 2K / 3.5K, tok/s |
|---|---|---|
| `deepseek41-2card-oneproc` (one process: 20 GiB pinned a card, about 9 GiB a card in RAM) | 23.8 | 148 / 143 |
| One process a card, every off-card expert pinned, `prefill-stage` off | 29.4 | 141 / 139 |
| `deepseek41-2card` (one process a card, `prefill-stage: on`, 2,048-token passes) | 27.3 | 1,512 / 1,327 |

Those 1017 runs used a 64 GiB pinned pool under PPC. The current two-card
1214 layouts both specify 40 GiB pinned and up to 24 GiB of ordinary RAM,
with file fallback. The historical prefill gain does not predict current
decode speed. See [current results](#recommended-quant-one-per-model-family).

## Comparing Windows rank arrivals

Set `BRILLIANCE_RANK_TIMING=1` before launching a multi-card model. At shutdown each
rank logs its last 64 model passes per phase (prefill, decode and mixed) at info level.
The `rank-arrival` timestamps use the same Windows performance clock across processes.
They measure when host threads enter the model pass. GPU execution and completion
can occur later. The recorder adds no GPU synchronization and writes no prompt text.

From a source checkout, run `python win/tools/rank_timing.py leader.log leader.log.rank1.log`
with the logs from **one** launch. Include every follower for process-per-card or use
the single server log for threaded TP. The tool shows median and maximum arrival spread
in microseconds, skips incomplete passes and rejects mixed runs or inconsistent rows.
A timing gap can help investigate uneven scheduling. It does not prove a lost transfer.

### Comparing mailbox rewrites

Set `BRILLIANCE_AR_DIAGNOSTICS=1` on the same launch to collect per-operation
counts for TP2 and TP4 host exchanges that use the resend protocol. Look for
`ar-exchange` on standard error when the last user of a mailbox releases it.
Each row covers one rank, group and operation since creation or counter reset.
For a phase comparison, use separate short and long workloads and keep the
rank logs. The mailbox totals span all phases, whereas the host timings above
are split by phase.

- `peer_blocks` counts each block once per peer per exchange hop. Divide total
  rewrites by that count and multiply by one million for `rewrites_per_million`.
  Combine rows using the raw counts, since the denominators can differ.
- `flag_wait` and `ack_wait` count rewrite attempts while waiting for a flag
  or acknowledgement. During a flag wait only the outgoing flag is checked.
  During an ACK wait, the four `ack_*` categories report which outgoing values
  matched at the peer immediately before the rewrite.
- A mismatch is a snapshot. It cannot establish which earlier store arrived.
  Count actual data resends and collective faults separately. Retry limits
  and deadlines are unchanged.

Enabling the counters adds pinned storage and reads of peer memory, which can
affect timing. With diagnostics off, block zero still checks one control word
per exchange and a rewrite checks the same switch. Leave diagnostics off when
measuring throughput.

## Windows GPU progress history

Set `BRILLIANCE_GPU_PACKETS=1` before starting the server to sample Windows
queue and DMA completions about once per second during stall monitoring. Each
process reads its own adapter nodes through D3DKMT, up to 32 per adapter.
Look for `gpu-packets` in each rank log. A stall or the first fatal HIP or
copy-list submission error prints cached deltas for the last interval and
the window of up to 12 samples, with PCI bus, node and sample age.

Missing samples and counter resets start a new window. A zero delta can mean
one long kernel. Activity on a different node or rank cannot establish progress
on a blocked stream. Keep the stream beacon, first HIP error and checkpoint
segment and request details with the logs. This sample rate cannot time a
40 ms failure. These readings never change health status or trigger a restart.

## Stopping a multi-card server

A stop is Ctrl-C or Ctrl-Break at the server's console, `tools\stop-server.ps1`, or the service's
stop. It runs the same steps in the same order whatever the server was doing, and each step has a
time bound. The bounds below are what a healthy stop keeps; the server does not end itself when one
is passed (only its own five-minute limits do, below), but the stop journal records it.

**What a stop does in each phase.**

- **Idle:** nothing is in flight. The drain finds no open response, the step loop is waiting for
  work and returns at once, and the teardown below follows. A few seconds in all on four cards.
- **Decoding:** the server takes no new request, and the responses already being sent run on, for
  up to `drain-timeout` (30 s by default). What is still open after that is ended. The step in
  flight then completes, and the step loop returns.
- **In the middle of a prompt's prefill:** the same drain. The prefill goes on, one chunk a step,
  until it ends or the drain time is up; then the request is ended, the chunk in flight completes
  on every card (the stop is taken between steps, never inside one), and the step loop returns.
  So a long prompt delays a stop by up to the drain time plus one chunk. A request ended this way
  gets HTTP 429 `server_overloaded` ("this model is stopping or leaving its cards; send the
  request again"); send it again once the server is back.

**What has been checked on four cards** (`flashnext-4card`, with nothing else running on the
machine): stops while idle, mid-decode, mid-prefill with the request finishing inside the drain
(prompts up to 200K tokens), and mid-prefill with the drain running out and ending the request
(a 250K-token prompt). Each was bounded, with every rank leaving at the same step and exit status
0, in about 35 s at the longest. A stop with a large build or test run beside the server is
untested (known issue 12).

**The steps, in order, with their bounds.**

| # | Step | Bound | What it waits for |
|---|---|---|---|
| 1 | The fleet sees the stop | 1 s | its loop's 100 ms tick |
| 2 | History thread joined | 2 s | its 200 ms tick |
| 3 | A model load or restore in progress gives up | 60 s | the load's next check of the stop |
| 4 | Each model's drain | `drain-timeout` (30 s) | the open responses; past it they are ended |
| 5 | The step loop returns | 10 s | the step in flight, at most one prefill chunk or one decode step, issued and finished by every rank |
| 6 | Every rank thread leaves its loop | 10 s | each card's thread finishing what it issued |
| 7 | The listener closes | 5 s | open connections |
| 8 | Each model's teardown, in reverse load order | 60 s each | steps 8a-8h |
| 8a | Each rank's streams checked for drained work | 2 s a rank | nothing: an observation, never a longer wait |
| 8b | Transfer streams synced, expert tiering quiesced | 10 s | copies into the activation arena |
| 8c | Each rank's context shut down, rank by rank | 10 s each | the rank's compute streams, then its device and pinned host arenas are freed |
| 8d | The cards unclaimed | 10 s | |
| 8e | KV stream mirrors and step state freed (pinned host memory) | 10 s | |
| 8f | The scheduler's staging freed | 10 s | |
| 8g | Each rank's program, pools and kernel instances freed | 10 s | the collectives' host mailboxes are freed here, after every rank's streams were synced in 8c |
| 8h | Host-mapped tables freed, plugins released | 10 s | |
| 9 | Remaining buffers swept | 10 s | |
| 10 | The process returns; the runtime libraries unload | | the HIP runtime's own teardown |

**The rules the order keeps.**

- A step is issued by every rank or by none, because a collective issued by some ranks waits on
  the others. The decision is made once for all of them, at the release: once a stop begins, no new
  step is released, and a step already released when it began is issued by every rank, which then
  waits for the others at the step's end before leaving. So a stop that lands just after a release
  delays the stop by that one step. Earlier, each rank checked for the stop on its own
  after the release, so a rank that woke late could leave a step its peers had issued; host tests
  at two and four ranks now stop at that moment. The stop journal still flags a rank that left its
  loop after a release without issuing (`SPLIT`), which should never appear.
- No memory a card may still read or write is freed before that card's streams are synced: the
  arenas after their own rank's sync, the collectives' host mailboxes only after every rank's.
- The syncs in 8b and 8c wait as long as the work they wait on. A kernel that never finishes (a
  collective whose peers never came) holds the stop there; the journal names the step and the card.
- The server's own outer limits: a step loop not back five minutes after the stop, or responses
  still held five minutes after they were ended, end the process with `radiance: fatal:` so a
  restart can bring the server back.
- **One stop is enough.** A second Ctrl-C or Ctrl-Break changes nothing: the server says it is
  already stopping, the drain goes on, and the process exits by itself. (Earlier versions ended the
  process at once on a second one, with work still on the cards.) Closing the console window still
  ends the server after the few seconds Windows allows. Never end a working server from Task Manager.

**The stop journal.** Set `BRILLIANCE_STOP_LOG` to a file, or to an existing folder (the journal is
then `radiance-stop-<pid>.log` in it), before the server starts. The server opens the file at start
and writes nothing more while it serves. During a stop it writes one line a step: when the stop
began and why, what each model was doing (idle, mid-decode, mid-prefill, with each request's
prompt length and how much of it was in), each step's begin and end with its time against its bound,
how each rank thread left its loop, whether each rank's streams had drained, and each release. Every
line is written through to the disk before the stop goes on, so if the machine stops responding the
journal still holds every step up to the last one that completed. A step that runs past its bound
is recorded while it still runs, at 1x, 2x, 4x ... its bound, so a step that never ends is named.
`win/tools/stop_log_check.py JOURNAL` reads a journal and answers BOUNDED, UNBOUNDED (a step over its
bound, a rank that skipped a step, a stream not drained) or TRUNCATED (no closing line: the process
or the machine stopped, and the last line and the open steps say where). A drain that timed out and
ended the open responses (the retire) is the designed path, not a failure: the checker lists it as
expected and it does not by itself make a stop UNBOUNDED.

## From Brilliance 0.2.2

- **Models:** 0.2.2's containers do not load; download the current ones
  ([Deprecated and unsupported models](#deprecated-and-unsupported-models) names each one's replacement).
- **Configuration:** a YAML file (`--config`), as upstream's; `serve.ps1 <profile>` replaces 0.2.2's
  launcher flags. `--check` validates a file without loading.
- **Windows service (preview):** `serve.ps1 -Install` now uses a YAML profile. The installer
  is designed to put the API key in a protected file and pass the file path on the command line.
  See the verification status in `SERVICE.md`.
- **Stopping:** Ctrl-C / Ctrl-Break drain, as in 0.2.2; never end a working server from Task
  Manager.
