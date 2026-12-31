![Brilliance](docs/img/banner.png)

<p align="center">
  <a href="#contributors"><img src="docs/img/contributors.svg" alt="THANK YOU CONTRIBUTORS" width="264" height="36"></a>
  <a href="#radiance-and-plugin-developers"><img src="docs/img/radiance-devs.svg" alt="THANK YOU RADIANCE DEVS" width="268" height="36"></a>
</p>

# Brilliance

> [!IMPORTANT]
> **This release establishes a new stable baseline for Brilliance.**
>
> Upgrades from previous versions are not supported. Please select your GPU below
> and install Brilliance in a new, empty folder. You can continue using your
> existing models. Back up any custom profiles and settings before installation.

Run AI models on Windows 11 x64 with AMD Radeon GPUs. Chat in **Desktop**, connect an
API client, or run a **Server** for other machines on your network. Inference stays on
your hardware. Download a verified model in the app or open a local `.rad` file.

## Choose your Windows download

### RDNA 4 | Radeon AI PRO R9700, RX 9070 and RX 9060 series

**[Download Brilliance Full for Windows](https://github.com/adamczhang/Brilliance/releases/download/v2026.12.31/Brilliance-2026.12.31-4ff1e0e-win64-full.zip)** ·
[Download Server only](https://github.com/adamczhang/Brilliance/releases/download/v2026.12.31/Brilliance-2026.12.31-4ff1e0e-win64-server.zip)

[Full SHA-256](https://github.com/adamczhang/Brilliance/releases/download/v2026.12.31/Brilliance-2026.12.31-4ff1e0e-win64-full.zip.sha256) · [Server SHA-256](https://github.com/adamczhang/Brilliance/releases/download/v2026.12.31/Brilliance-2026.12.31-4ff1e0e-win64-server.zip.sha256) · [Release notes](https://github.com/adamczhang/Brilliance/releases/tag/v2026.12.31)

[Choose an edition](#choose-an-edition) · [Install](#installation) · [First chat](#first-chat-in-desktop) ·
[First API request](#4-start-a-server) · [Get help](#getting-help)

Choose **Full** for Desktop or **Server** for an API host. Both are ready to
run. RX 9070 and RX 9060 series support is in preview. For CPU use, see the
[CPU preview](#serving-on-the-cpu).

### RDNA 3 | Radeon RX 7000 desktop cards

[![Download RDNA 3 source ZIP (build required)](docs/img/rdna3-source.svg)](https://github.com/adamczhang/Brilliance/archive/refs/tags/v2026.12.31.zip)

**Build required.** [Find your card and follow the Windows build steps](#rdna-3-on-windows).
This ZIP contains source code for experimental use with one GPU.
The Full and Server downloads above only include RDNA 4 GPU kernels.

## Documentation

| I want to… | Guide |
|---|---|
| Choose a file, chat, use an agent or switch models | [Desktop](win/DASHBOARD.md) |
| Serve a model, connect an app or set up a Windows service | [Server](win/SERVER.md) |
| Find a profile that fits my GPU and system memory | [Models](win/SUPPORT.md) |
| Compare speed, run a benchmark or tune a workload | [Performance](win/PERFORMANCE.md) |
| Look up a switch, profile setting or advanced feature | [Reference](REFERENCE.md) |
| Diagnose a failure, update, repair or roll back | [Troubleshooting](win/TROUBLESHOOTING.md) |

## Choose an edition

For RX 7000 GPU acceleration, use the [RDNA 3 source build](#rdna-3-on-windows).
The editions below cover RDNA 4 and the CPU preview.

| Choose | Download suffix | What you can do |
|---|---|---|
| **Full** for this PC | `-win64-full.zip` | Chat in Desktop, measure speed with BetterBench, inspect or convert models and use everything in Server. See **Tools** in the extracted `README.txt`. |
| **Server** for an API host | `-win64-server.zip` | Run the same models, open the Fleet web dashboard, manage downloads, collect reports and run a Windows service. |

For RDNA 4 or CPU use, pick **Full** if you're unsure. Both editions include Python, FFmpeg and an updater.
**Check the filename ending even when the dates match.** Choose the ZIP ending in `-full.zip` or `-server.zip`.
If you installed the December 27 Brilliance 2 ZIP, [review the migration steps](win/TROUBLESHOOTING.md#move-from-the-december-27-portable-release) before updating.
A plain `-win64.zip` for a new release is only for the legacy updater. Choose Full or Server for a manual installation.

## Status

This guide covers Brilliance 2026.12.31. The date is the source version.
Built-in profiles now resolve `brl://hf/` under your model folder.
For example, keep a model in `owner\repository\model.rad` under that folder.
Choose the folder in Desktop or pass `-ModelDir` to the launcher.
These references are local. Downloading still requires a separate request.
The first line of the extracted `README.txt` names the edition.
[Earlier release notes](#release-history) describe the software as it shipped.

## What changed in this release

- **Desktop opens on Models.** Its chat client, µPi, handles both ordinary Chat
  and Agent mode, which can read files in a folder you choose. Keep your old
  installation if you need your Brilliance 2 chat history.
- **Desktop and the command line share launch settings.** Standalone Desktop
  can use an existing local Full or Server installation as its engine.
- **Radiance 2.14.0 and KTQ r0.7.17** are the two [inference providers](win/SUPPORT.md#plugins).
  The launcher selects one from the profile and model. Custom GPU profiles can
  use [OpenCast 7.0.0](REFERENCE.md#radianceopencast) with a matching `.ocast` bundle
  and shim. The Protocol v4 tap is unavailable on Windows.
- **[Muse Glimmer 1.5 QAD IQ4R-V4](win/SUPPORT.md#muse-glimmer-15-30b-qad-iq4r-v4)**
  runs on one 32 GB card through standard Radiance. Both editions handled text,
  prompt reuse and PNG images on one R9700. We still recommend KTQuant v2.2 M595.
- **[Expert offloading and dynamic expert caching](win/DASHBOARD.md#expert-offloading-and-dynamic-expert-caching)**
  are separate controls in Desktop. On compatible presets, choose where to store
  experts and whether the engine can change which ones stay in VRAM.
- **One updater per installation.** Update, repair and roll back the whole edition.
  Stop all its servers and quit Desktop first. [Update instructions](#updating)

For the latest presets, measured gains and regressions, see the
[speed card](win/PERFORMANCE.md#speed-card-measurements). Check
[model compatibility](win/SUPPORT.md#find-your-model-file) before reusing older files.

## Installation

[Desktop chat](#first-chat-in-desktop) · [Server launch](#4-start-a-server) · [API request](#5-send-a-first-request)

### 1. Requirements

Use a writable folder on Windows 11 x64. The tested AMD driver is Adrenalin 26.11.2
(32.0.32029.2010). Desktop also needs Microsoft Edge WebView2. The ZIP includes Python and the inference runtime. You can leave the developer toolchain uninstalled.

| Hardware | Where to start |
|---|---|
| Radeon AI PRO R9700, 32 GB, `gfx1201` | Tested on one, two and four cards. Start with MiniCPM5-2B. |
| RX 9070 series or RX 9060 series | Preview. Check [16 GB cards](#16-gb-cards) and the [Full validation guide](win/rdna4/VALIDATE-RDNA4.md). |
| RX 7900 series, 7800 XT, 7700 XT, 7600, 7600 XT or 7650 GRE | [RDNA 3 source build](#rdna-3-on-windows), experimental on one GPU. |
| Other GPUs or no supported GPU | Try the [CPU preview](#serving-on-the-cpu) with a small model. |

Check available system RAM as well as VRAM. Large models can use tens of GiB of
host memory even with several GPUs. Keep at least 6 GiB free for Windows and
other applications. Allow disk space for the ZIP, extraction, downloads and any
temporary parts. [Memory planning](win/SUPPORT.md#windows-memory-budget)

### 2. Get the package

1. Download the ZIP for [Full or Server](#choose-your-windows-download). Save the matching [Full checksum](https://github.com/adamczhang/Brilliance/releases/download/v2026.12.31/Brilliance-2026.12.31-4ff1e0e-win64-full.zip.sha256) or [Server checksum](https://github.com/adamczhang/Brilliance/releases/download/v2026.12.31/Brilliance-2026.12.31-4ff1e0e-win64-server.zip.sha256) in the same folder as the ZIP.
2. Open PowerShell there and paste the whole block. Enter the filename or paste Explorer's **Copy as path** result. Continue only if you see `Verified`.

```powershell
& {
    $zip = (Read-Host 'ZIP filename or path').Trim().Trim('"')
    $expected = ((Get-Content -LiteralPath "$zip.sha256" -Raw -ErrorAction Stop).Trim() -split '\s+')[0]
    $actual = (Get-FileHash -LiteralPath $zip -Algorithm SHA256 -ErrorAction Stop).Hash
    if ($expected -ne $actual) { throw 'Checksum mismatch. Download the ZIP and checksum again.' }
    "Verified $zip"
}
```

3. Choose **Extract All…** and set the destination to a new, empty, writable folder such as `C:\Brilliance`.
   The ZIP puts the launchers directly there. Spaces are fine. Avoid `!` and `%`.
   Keep the full path within 146 characters, including room for `\versions\<version>` where the updater installs each version.
   Open `README.txt` for the quick start and find offline guides in `docs`.

### 3. Get a model

A profile pairs a model with launch settings. The starter uses one GPU and a separate
**3.04 GiB** download. Check the [model licence](win/model-licenses/index.md) first.
Already have `minicpm5-2b-iq8r.rad`? Use it offline. For **Server**, [start here](#4-start-a-server).

#### First chat in Desktop

1. In **Full**, open `Brilliance Desktop.exe`. If prompted, install the Microsoft Edge WebView2 Runtime for x64 and reopen Desktop.
2. In **Models → Verified models**, search for `MiniCPM5`. Choose **MiniCPM5 2B IQ8R** and check **Load profile** for `minicpm5-2b-1card`.
   For an existing file, select it under **Installed** or choose **Open .rad…**. Desktop uses it in place.
   Under **Preset**, check the suggested filename match or select the starter profile yourself.
3. Under **GPUs**, pick one discrete card by PCI bus. Automatic selection uses saved choices or the first discrete GPU.
   To connect another app, [enable the local API](#connect-a-client) before loading.
4. If you see **Load**, choose it. Otherwise choose **Review download…** and check the source (`StillDeadcode/minicpm5-2b-iq8r`) and free space.
   Use **Browse** to choose an external folder, or enter a path and choose **Check folder**.
   Choose **Download and load** or, if the file is already there, **Load without downloading**.
5. Wait for **Ready**. Open **Chat**, enter `What is the capital of France?` and press Enter. Look for a reply naming Paris.

**Copy replies before switching or quitting.** Chat stays in memory with no save prompt.
To change models, select another [local file](win/DASHBOARD.md#load-a-model) and choose **Switch**.
Choose **Stop** in the server bar before downloading another model or starting a separate server.

<details>
<summary>Model filenames, repositories, sizes and profile names</summary>

| Container file | Repository | Size | Profiles |
|---|---|---|---|
| `minicpm5-2b-iq8r.rad` | [`StillDeadcode/minicpm5-2b-iq8r`](https://huggingface.co/StillDeadcode/minicpm5-2b-iq8r) | 3.04 GiB | `minicpm5-2b-1card` |
| `inkling-2-mini-iq4r-v4.rad` | [`StillDeadcode/inkling-2-mini-iq4r-v4`](https://huggingface.co/StillDeadcode/inkling-2-mini-iq4r-v4) | 14.43 GiB | `inkling2-mini-iqr-v4-1card`, `inkling2-mini-iqr-v4-1card-16g` |
| `qwen3.8-27b-iq4r-l-v4.rad` | [`StillDeadcode/qwen3.8-27b-iqr-v4`](https://huggingface.co/StillDeadcode/qwen3.8-27b-iqr-v4) | 17.42 GiB | `qwen27-preview` |
| `qwen3.8-27b-iq8r-v4.rad` | the same repository | 27.58 GiB | `qwen27-iq8r-1card`, `qwen27-iq8r-2card` |
| `gemma4-31b-a4.rad` | `keptn/gemma4-31b-a4` (archived; use a local copy) | 19.95 GiB | `gemma4-31b-1card` |
| `gemma4-12b-i8g.rad` | `keptn/gemma4-12b-i8g` (archived; use a local copy) | 13.79 GiB | `gemma4-12b-1card` |
| `qwen3.6-35b-a3b-iq8r.rad` | [`StillDeadcode/qwen3.6-35b-a3b-iq8r`](https://huggingface.co/StillDeadcode/qwen3.6-35b-a3b-iq8r) | 35.04 GiB | `qwen36-35b-2card` |
| `nemotron-3.5-bolt-e4b-i8g.rad` (drafter included) | `keptn/nemotron-3.5-bolt-e4b-i8g` (local copy) | 12.85 GiB | `nemotron-bolt-e4b-i8g-1card`, `nemotron-bolt-e4b-i8g-1card-16g`, `nemotron-bolt-e4b-i8g-1card-fixed` |
| `nemotron-3.5-bolt-e4b-a4.rad` (drafter included) | `keptn/nemotron-3.5-bolt-e4b-a4` (local copy) | 11.52 GiB | `nemotron-bolt-e4b-a4-1card` |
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
| `ling-3.0-flash-sante-w4a8.rad` (drafter included) | `keptn/ling-3.0-flash-sante-w4a8` at `6bd26bf59df74389c47b48657397e662d76006e9` (local copy) | 64.10 GiB | `ling-sante-w4a8-2card`, `ling-sante-w4a8-4card`, `ling-sante-w4a8-2card-depth2` |
| `ling-3.0-flash-sante-exl3-v3-m300.rad` (drafter included) | `keptn/ling-3.0-flash-sante-exl3` at `c9dea325a01067f48c0dfb976fccee93a09f2fb2` (local copy) | 47.70 GiB | `ling-sante-exl3-m300-2card`, `ling-sante-exl3-m300-4card`, `ling-sante-exl3-m300-2card-depth2` |
| `qwen4-35b-a3b-iq4r-v4-df2.rad` | [`davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2`](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2) | 39.85 GiB | `qwen4-35b-1card-df2`, `qwen4-35b-1card-df2-fixed`, `qwen4-35b-1card-16g`, `qwen4-35b-1card-16g-brad`, `qwen4-35b-2card-df2`, `qwen4-35b-2card-df2-fixed`, `qwen4-35b-2card-df2-fixed-ctl`, `qwen4-35b-2card-df2-fixed-q4p` |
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
| `muse-glimmer-1.5-30b-ktq-v1-m595-dflash2.rad` (v2.3, drafter included, save under `v2.3/`) | [`ktquant/muse-glimmer-1.5-30b-ktq`](https://huggingface.co/ktquant/muse-glimmer-1.5-30b-ktq/tree/e2166990a64c2cd77a291304dcf4b59078b74210) | 26.68 GiB | `muse-glimmer-1.5-30b-ktq-1card-m595-v23`, `muse-glimmer-1.5-30b-ktq-2card-m595-v23` |
| `Muse-Glimmer-1.5-30B-INT4-QAD-IQ4R-V4-DFlash2-Vision.rad` (drafter included) | [`magiccodingman/Muse-Glimmer-1.5-30B-INT4-QAD-IQR-V4`](https://huggingface.co/magiccodingman/Muse-Glimmer-1.5-30B-INT4-QAD-IQR-V4/tree/c35045ed934d625d2cd12712ba92fff1dea16952) | 18.97 GiB | `muse-glimmer-1.5-30b-qad-iq4r-1card` |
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
| `ernie55-iqr-v4-u3.rad` (requires eniga's `ernie55-chat-template.jinja` from the same repository) | `eniga/ernie-5.5-flash-iqr-v4` (local copy) | 127.0 GiB | `ernie55-2card-iqr` |
| `ernie55-u21.rad` (with eniga's `ernie55-chat-template.jinja`, which the profiles fetch) | [`Changlang1/ernie55-u21`](https://huggingface.co/Changlang1/ernie55-u21) | 121.44 GiB | `ernie55-u21-2card`, `ernie55-u21-2card-verify3` |
| `mistral-medium-3.5-128b-q4_k_m.rad` (eight parts; `-Fetch` joins them) | [`dad-vibes/Mistral-Medium-3.5-128B-Q4_K_M-rad`](https://huggingface.co/dad-vibes/Mistral-Medium-3.5-128B-Q4_K_M-rad) | 73.02 GiB | `mistral-medium-35-4card`, `mistral-medium-35-4card-eagle`, `mistral-medium-35-4card-vision` |
| `medium-eagle-q8_0.rad`, Mistral's EAGLE drafter, a file of its own | [`dad-vibes/Mistral-Medium-3.5-128B-EAGLE-rad`](https://huggingface.co/dad-vibes/Mistral-Medium-3.5-128B-EAGLE-rad) | 3.04 GiB | `mistral-medium-35-4card`, `mistral-medium-35-4card-eagle`, `mistral-medium-35-4card-vision` ([A drafter of its own](#a-drafter-of-its-own)) |
| `mistral-medium-3.5-pixtral-sidecar.rad`, the picture tower, a sidecar of its own | [`dad-vibes/Mistral-Medium-3.5-128B-vision-rad`](https://huggingface.co/dad-vibes/Mistral-Medium-3.5-128B-vision-rad) | 4.99 GiB | `mistral-medium-35-4card-vision` |
| `mistral-medium-3.5-128b-q4_k_s-eagle.rad` (eight parts; the drafter inside) | [`dad-vibes/Mistral-Medium-3.5-128B-Q4_K_S-EAGLE-rad`](https://huggingface.co/dad-vibes/Mistral-Medium-3.5-128B-Q4_K_S-EAGLE-rad) | 71.05 GiB | `mistral-medium-35-4card-q4ks-eagle` |
| `glm53-flash-iqr-v4.rad` | [`animusnull/glm-5.3-flash-iqr-v4`](https://huggingface.co/animusnull/glm-5.3-flash-iqr-v4) | 158.94 GiB | `glm53-flash-4card-ppc-decode`, `glm53-flash-4card-ppc`, `glm53-flash-4card` |
| `glm53-flash-iqr-v4-mtp.rad` | [`AustinM731/glm-5.3-flash-iqr-v4-mtp`](https://huggingface.co/AustinM731/glm-5.3-flash-iqr-v4-mtp) | 162.60 GiB | `glm53-flash-4card-ppc-decode-mtp` |
| `gpt-oss-120b-iq4r-v4.rad` | [`AustinM731/gpt-oss-120b-iq4r-v4`](https://huggingface.co/AustinM731/gpt-oss-120b-iq4r-v4) | 64.31 GiB | `gpt-oss-120b-iq4r-v4-4card` |

</details>

#### Fetching with the launcher

- **Desktop** normally downloads to `user\models` inside the installation. Back it up before deleting the folder.
  Desktop remembers a custom destination per profile after a successful download.
  To reuse the file in Server, choose **Model file → Copy path** and pass that path with `-Model`.
- **Server** uses `%LOCALAPPDATA%\radiance\hf` by default, or `%XDG_CACHE_HOME%\radiance\hf` if set.
  Repeat `-Fetch` to resume or reuse a download.
- Run `& ".\Brilliance Server.cmd" -Setup` to save defaults, including a model folder shared with Desktop in Full.
  Use `-Show` to check [effective settings](REFERENCE.md). A custom YAML file in `user\profiles`
  takes precedence over a bundled profile of the same name.

#### A drafter of its own

A drafter proposes tokens that the main model checks. Some profiles need a separate
file for this, including `mistral-medium-35-4card`. Use `-Fetch` to get the declared
files, `-Draft` with an existing path, or `-Draft off` to disable drafting. Check the
launch report if a model is slower than expected. [Profile notes](win/SUPPORT.md#models-and-card-counts)

### 4. Start a server

In **Server** or **Full**, open the folder containing `Brilliance Server.cmd`
in File Explorer. Type `powershell` in the address bar and press Enter.
Existing scripts can keep calling `serve.ps1` in the same folder. Both launchers use the same engine manager.

To [browse profiles offline](win/SERVER.md#find-a-profile-offline), run
`& ".\Brilliance Server.cmd" -ListProfiles`. Add a search term such as `qwen4`
to narrow the list. Use `-ProfileInfo` with a name or YAML path to find
the file and review built-in settings. Save a default with `-Setup -Profile minicpm5-2b-1card`.

With several GPUs, open **Device Manager → Display adapters → your card → Properties → General**.
Read **Location**. For PCI bus 3, add `-Bus 3` to both commands. Use the decimal bus number.

For an offline start, replace `-Fetch` in both commands with `-Model "C:\My Models\minicpm5-2b-iq8r.rad"` using your path.

```powershell
& ".\Brilliance Server.cmd" minicpm5-2b-1card -Fetch -WhatIf
```

Check the file, destination and card in the preview. With `-Fetch`, it may contact Hugging Face.
Remove `-WhatIf` to start the server.

```powershell
& ".\Brilliance Server.cmd" minicpm5-2b-1card -Fetch
```

If prompted, press Enter for defaults. Leave the window open. Wait for the listening address and check the model ID.
Use your own address and credentials if you changed the defaults.
For a [two-card profile](win/SERVER.md#choosing-cards), `-Bus 3,9` selects those buses in order.

### 5. Send a first request

Open another PowerShell window. The default Server starter allows these checks
and chat on this PC without a key. Look for a reply naming Paris.

```powershell
$base = 'http://127.0.0.1:8000'
Invoke-RestMethod "$base/health"
(Invoke-RestMethod "$base/v1/models").data.id
$body = @{
    model = 'minicpm5-2b'
    messages = @(@{ role = 'user'; content = 'What is the capital of France?' })
    temperature = 0
    max_tokens = 64
} | ConvertTo-Json -Depth 4
$reply = Invoke-RestMethod "$base/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $body
$reply.choices[0].message.content
```

#### Connect a client

| Client | Address with default settings |
|---|---|
| OpenAI-compatible Chat Completions or Responses | `http://127.0.0.1:8000/v1` |
| Anthropic-compatible Messages | `http://127.0.0.1:8000` |
| Fleet in a browser | `http://127.0.0.1:8000/` |

Use the profile name to launch and the ID from `/v1/models` for requests.
In Fleet, **Engine Sandbox** lets you try a request.
The separate [`sandbox` profile](win/SERVER.md#sandbox-and-fleet) serves multiple models.
Fleet **Start**, **Stop** and `POST /admin/reload` require an API or operator key even on this PC.
By default, protected reads such as diagnostics and fleet history also require credentials.

**Desktop** generates a private chat key by default. For another app, select **Advanced → Enable local API** before loading
and enter a [key reference](win/DASHBOARD.md#connect-a-local-api-client) such as `env:RADIANCE_API_KEY` for a variable available to Desktop.
Desktop reads the key at launch. Choose **Reload with changes** to apply changes to a running model.
Copy the URL and model ID from **Details**. Give the trusted client the actual key from your variable or key file.

### 6. Stop it

Press Ctrl+C once in the server window. Wait for the prompt to return before
starting another profile. For [background operation](win/SERVER.md#management-commands), keep the process ID.

### 7. Serve the local network

Keep the default loopback address for a client on this PC. For a trusted LAN,
set a key using an environment or protected file reference, restrict the firewall
to the clients that need access and follow the [Server guide](win/SERVER.md#serve-a-private-network).
Plain HTTP leaves traffic readable on the network. Use a protected connection
for sensitive data. **An API key also grants administration.** Share it only with trusted operators.
Before serving other people, review the [terms template](win/TERMS-OF-USE.md)
and the licence for each model.

### 8. Optional: run as a Windows service

First prove the profile in the foreground. A service runs as LocalSystem and
needs administrator-controlled paths. Follow the [service guide](win/SERVER.md#installing-a-service)
for registration, logging, replacement and removal.

### Serving on the CPU

Try `& ".\Brilliance Server.cmd" minicpm5-2b-1card -Fetch -Cpu`. Omit card
selectors. The CPU preview disables speculative decoding and uses the host
backend. Allow more time for generation.

### Updating

**Coming from Brilliance 2?** Back up your settings and custom profiles first.
For a manual installation, [use a fresh folder](win/TROUBLESHOOTING.md#install-in-a-fresh-folder-or-change-editions).
Point it at your existing models and copy only your own profiles into `user\profiles`.
Leave the old program files and rollback folders untouched. For the December 27 updater,
[review the migration steps and rollback limits](win/TROUBLESHOOTING.md#move-from-the-december-27-portable-release)
before accepting any update.

**Already using Full or Server?** You can still [update, repair or roll back](win/TROUBLESHOOTING.md#updates-and-recovery)
within the same edition. To switch between Full and Server, use a separate folder.

This release removes `flashnext-coder-gguf-1card` and its GGUF tools. Check old scripts and saved defaults.
See [profile changes](win/SUPPORT.md#what-the-december-29-profile-review-established) for Glimmer, DeepSeek, Qwen4 and Sandbox.

### Getting help

In Desktop, open **Help → Tools by task** for GPU checks, model inspection,
conversion, benchmarks, [support reports](REFERENCE.md#managepy-support-for-diagnostic-reports)
and help with a stalled server.

Start with [Troubleshooting](win/TROUBLESHOOTING.md) if the app won't open,
a download stops or a model fails to load. Check [known issues](win/TROUBLESHOOTING.md#known-issues)
before sharing a report. Review logs for keys, prompts and private paths first.

## Recommended models

**For current speeds**, see the [Brilliance speed card](win/PERFORMANCE.md#speed-card-measurements).
The launcher's setup wizard (`-Setup`) still uses the **earlier Radiance 2.13.0** results below to suggest profiles.
Figures are output tokens per second for one request after 5,000 uncached input tokens.
They exclude prefill and count 256 greedy output tokens, including reasoning. Each entry passed
separate input checks. A dash means no recommendation for that card count. [Test settings](win/SUPPORT.md#recommended-quant-one-per-model-family)

**Plan on local copies** for both archived Gemma 4 sources. Anonymous downloads also failed for
eniga’s ERNIE IQR, both Bolt E4B files and the pinned Ling Sante W4A8 and EXL3 revisions.
Check the [matching file and companions](win/SUPPORT.md#find-your-model-file) before choosing a profile.

| Model | Download | Profile | 1 card | 2 cards | 4 cards |
|---|---|---|---|---|---|
| ERNIE-5.5-Flash-Preview | 4 cards: [gostar77's IQ3R-S](https://huggingface.co/gostar77/ernie-5.5-flash-iq8r-dspark-radiance), `ernie55-iq3rs-iq8r-h8-dspark-experimental.rad`; 2 cards: eniga's IQR-V4 (local copy) | `ernie55-4card-iq3rs-ppc-dspark` (4), `ernie55-2card-iqr` (2, preview); its own server, not in the Sandbox | — | 12.38 | 92.21 |
| DeepSeek-V4.1-Flash-1214 | [V2 with DSpark](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-IQR-V4-1.83bpw-RAD/tree/50f2f4ff3e0e54f6613e276d434c31243bd34371) | `deepseek41-4card-pearcenator-v2` (4) | — | — | 57.95 |
| Hy4.1 Flash | 2 cards — [Dyluhn's KTQ M350](https://huggingface.co/Dyluhn/Hy4.1-flash-KTQ-3.5bpw-radiance), 4 cards — [Pearcenator's IQR-V4 4.66 bpw V2](https://huggingface.co/Pearcenator/Hy4.1-flash-IQR-V4-4.66bpw-RAD/tree/3a006e789ba65bf03668cd455ec4e477ed02da71) | `hy41-ktq-2card` (2), `hy41-iqr-4card` (4) | — | 87.04 | 144.85 |
| Qwen3.8-Flash-Next | [IQR-V4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4) | `flashnext-4card` (4), `flashnext-2card` (2) | — | 171.60 | 216.65 |
| Qwen4-35B-A3B | 1 card — [davetha's IQ4R-V4 + DFlash2](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2), 2 cards — [IQ8R + DFlash2](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn) | `qwen4-35b-1card-df2` (1), `qwen4-35b-iq8r-df2-2card` (2) | 218.81 | 269.25 | — |
| Qwen4-35B-A3B, 16 GB cards | davetha's IQ4R-V4 + DFlash2 | `qwen4-35b-1card-16g` (1) | 128.39 | — | — |
| Qwen3.8-27B | [IQ4R-L-V4](https://huggingface.co/StillDeadcode/qwen3.8-27b-iqr-v4) on one card, IQ8R-V4 on two | `qwen27-preview` (1), `qwen27-iq8r-2card` (2) | 76.94 | 103.93 | — |
| Inkling 2 Mini | [StillDeadcode's IQ4R-V4 + DFlash2](https://huggingface.co/StillDeadcode/inkling-2-mini-iq4r-v4) | `inkling2-mini-iqr-v4-1card` | 118.57 | — | — |
| Nemotron 3.5 Bolt E4B | keptn's I8G + DFlash (local copy) | `nemotron-bolt-e4b-i8g-1card` | 170.40 | — | — |
| Nemotron 3.5 Bolt 74B-A9B | [keptn's W4A8 + LiLiCorr](https://huggingface.co/keptn/nemotron-3.5-bolt-74b-a9b-w4a8) | `nemotron-bolt-74b-2card` | — | 145.86 | — |
| Nemotron Cascade 3 30B | [kr4ckhe4d's IQ6R](https://huggingface.co/kr4ckhe4d/Nemotron-Labs-Cascade-3-30B-A3B-Radiance-IQ6R) | `nemotron-cascade-3-30b-iq6r-1card` | 131.05 | — | — |
| Ornith 1.5 9B | [keptn's IQ8R](https://huggingface.co/keptn/ornith-1.5-9b-iq8r) | `ornith-1.5-9b-1card` | 117.01 | — | — |
| Ornith 1.5 35B-A3B | [keptn's W4A8](https://huggingface.co/keptn/ornith-1.5-35b-a3b-w4a8) | `ornith-1.5-35b-1card` | 166.76 | — | — |
| Ornith 1.5 122B | [keptn's W4A8 + DFlash2](https://huggingface.co/keptn/ornith-1.5-122b-w4a8-dflash2) | `ornith-1.5-122b-4card` | — | — | 162.92 |
| NemoChonk Nano 95B-A7B | [Daniel’s IQ2R-XL + DFlash2](https://huggingface.co/danielcherubini/NemoChonk-Nano-95B-A7B-Preview-Radiance/tree/11bc838b60d36f8c5e60165e7e9f05cba9570017) (1), [KTQ V1-Next M382 + MTP](https://huggingface.co/ktquant/nemochonk-nano-95B-a7b-preview-ktq/tree/9974d467bb246b76f7f2783e1abf1f70a88e7268/v1-next) | `nemochonk-nano-iq2r-xl-df2-1card` (1), `nemochonk-nano-ktq-next-m382-2card` (2) | 110.94 | 219.71 | — |
| NemoChonk Flash 422B | [Pruned IQ3R-S](https://huggingface.co/gostar77/NemoChonk-Flash-422B-IQ3R-Pruned-RAD/tree/a9a26d7b790a1c94ff9f315a5e392419c22c1d29) | `nemochonk-flash-pruned-4card` (4) | — | — | 69.70 |
| Muse Glimmer 30B | [StillDeadcode/muse-glimmer-30b-iq8r-dflash](https://huggingface.co/StillDeadcode/muse-glimmer-30b-iq8r-dflash) | `muse-glimmer-30b-2card` | — | 67.84 | — |
| Muse Glimmer 1.5 30B | [KTQuant v2.2 M595](https://huggingface.co/ktquant/muse-glimmer-1.5-30b-ktq): `muse-glimmer-1.5-30b-ktq-v1-m595-dflash2.rad` | `muse-glimmer-1.5-30b-ktq-1card-m595` (1), `muse-glimmer-1.5-30b-ktq-2card-m595` (2) | 71.92 | 118.64 | — |
| Qwen3.6-35B-A3B | [StillDeadcode/qwen3.6-35b-a3b-iq8r](https://huggingface.co/StillDeadcode/qwen3.6-35b-a3b-iq8r) | `qwen36-35b-2card` | — | 234.35 | — |
| GPT-OSS 120B | [IQ4R-V4](https://huggingface.co/AustinM731/gpt-oss-120b-iq4r-v4) | `gpt-oss-120b-iq4r-v4-4card` | — | — | 121.60 |

**NemoSand Nano** requires the 245.65 GiB joined file, which was unavailable
for this measurement. [Join all 25 parts](https://huggingface.co/dad-vibes/NemoSand-Nano-KTQ_H385-Q8_0-Radiance)
before starting. See [setup](win/SUPPORT.md#nemosand-nano-h385-q8_0) and
[licence terms](win/licenses/NemoSand.LICENSE).

**NemoChonk Nano** uses system RAM for the image encoder by default.
See the [RAM and VRAM options](docs/NEMOCHONK.md#pictures-on-nano).

### Choosing a profile

The tables keep the names used for the measurements. Those names still
work as aliases. The [new names](win/SUPPORT.md#how-to-read-a-profile-name)
identify the model, quantization, hardware, features and expert settings.
YAML filenames stay the same.

- **One conversation.** Read the single-request column for your card count.
  Check the input types, context and licence before choosing a faster file.
- **Several users.** Use [measured concurrent totals](win/PERFORMANCE.md#speed-card-measurements).
  The total is shared across clients. A large total can hide a slow last request.
- **A model larger than VRAM.** Use `-Advise` on a multi-card profile. One process
  per card can increase the Windows pin budget. A larger pool can reduce reads
  from ordinary RAM or disk. [Check the actual placement](win/SUPPORT.md#how-to-read-the-evidence).
- **Limited pinned memory.** In Desktop, check [Expert offloading and Dynamic expert caching](win/DASHBOARD.md#expert-offloading-and-dynamic-expert-caching).
  Streaming can reduce the pinned pool. It still needs pinned buffers and can slow replies.
- **Images, audio or video.** Check [model capabilities](win/SUPPORT.md#choosing-a-model-for-media).
  Support for reading an image and support for generating one are different capabilities.
- **A local conversion.** Check the [container and its required files](win/SUPPORT.md#find-your-model-file).
  Raw GGUF files need conversion. The installed providers are Radiance and KTQ.

### 16 GB cards

On a 16 GB GPU, start small. The `qwen4-35b-1card-16g` profile limits GPU memory to
14,336 MiB and allows two requests. With this cap on an R9700 the single-request
rate was 185.79 tok/s and the two-request total was 311.35 tok/s. A physical RX
card can have different limits. Close other VRAM-heavy applications and check
available host memory. Avoid the 16 GB presets on 8 GB cards.

For a larger pinned pool, try jazzatar's optional
[Qwen4 preset](win/SUPPORT.md#qwen4-with-a-15-gib-gpu-budget).
It leaves less room for the desktop. The integrated 15 GiB presets were
checked on a capped R9700 and remain unverified on native 16 GB hardware.
The 14 GiB preset remains the default.

## Supported models

The table pairs each model with a profile and the number of GPUs it uses.
[Support status definitions](win/SUPPORT.md#at-a-glance) distinguish previews,
tested configurations and outstanding checks. See the [profile audit](win/SUPPORT.md#profile-coverage)
for what ran on Brilliance.

<details>
<summary>Models, status and card counts</summary>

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
| Nemotron Cascade 3 30B IQ6R and IQ4R-V4 | **Preview** | `nemotron-cascade-3-30b-iq6r-1card` (1, recommended), `nemotron-cascade-3-30b-iq4r-1card` (1) |
| Ornith 1.5 9B IQ8R | **Preview** | `ornith-1.5-9b-1card` (1, recommended); `ornith-1.5-9b-1card-16g` (1, 16 GB cards) |
| Ornith 1.5 35B-A3B W4A8 | **Preview** | `ornith-1.5-35b-1card` (1, recommended); `ornith-1.5-35b-1card-16g` (1, 16 GB cards) |
| Ornith 1.5 122B W4A8 + DFlash2 | **Preview** | `ornith-1.5-122b-4card` (4, recommended) |
| Relic-Y2K-20B-Chat (ChatY2K) | **Preview** | `relic-y2k-20b-iq8r-v4-1card` (1), [IQ8R-V4 setup](win/SUPPORT.md#relic-y2k-20b-chat) |
| NemoSand Nano H385 Q8_0 | **Preview** | `nemosand-nano-2card` (2), joined file, fixed MTP3 and eight text slots; `nemosand-nano-2card-long` (2) for long prompts; `nemosand-nano-4card` (4) |
| NemoChonk Flash pruned IQ3R GPTQ | **Preview** | `nemochonk-flash-pruned-iq3r-gptq-4card` (4), text, tools and pictures |
| NemoChonk Flash pruned IQ3R-S | **Preview** | `nemochonk-flash-pruned-4card` (4, recommended), text, tools and pictures |
| DeepSeek 1214 V2 | **Preview** | `deepseek41-4card-pearcenator-v2` (4, recommended), text and pictures. For [concurrent text](win/SUPPORT.md#deepseek-v41-flash-1214-iqr-v4-u2fast), `deepseek41-4card-pearcenator-v2-equal` (4) or `deepseek41-4card-pearcenator-v2-uneven` (4). |
| NemoChonk Nano 95B-A7B Preview | **Preview** | `nemochonk-nano-iq2r-xl-df2-1card` (1, recommended), `nemochonk-nano-iq2r-xl-df2-2card` (2), `nemochonk-nano-ktq-2card-mtp` (2), [M382](docs/NEMOCHONK.md#nano-ktq-v1-next-m382) `nemochonk-nano-ktq-next-m382-2card` (2, recommended), `nemochonk-nano-ktq-next-m382-4card` (4), `nemochonk-nano-2card` (2), [IQ8R text, pictures and MTP](docs/NEMOCHONK.md) |
| Ling 3.0 Flash Sante W4A8 | **Preview** | `ling-sante-w4a8-2card` (2), `ling-sante-w4a8-4card` (4) |
| Ling 3.0 Flash Sante EXL3-V3 m300 | **Preview** | `ling-sante-exl3-m300-2card` (2), `ling-sante-exl3-m300-4card` (4) |
| Qwen4-35B-A3B (IQ4R-V4, IQ8R) | **Preview** | `qwen4-35b-1card-df2` (1, recommended), `qwen4-35b-1card-df2-fixed`, `qwen4-35b-1card-mtp`, `qwen4-35b-1card-16g` (1, recommended for 16 GB cards), `qwen4-35b-1card-16g-brad` (1, optional 15 GiB budget), `qwen4-35b-2card-df2`, `qwen4-35b-2card-df2-fixed`, `qwen4-35b-2card-df2-fixed-ctl`, `qwen4-35b-2card-df2-fixed-q4p`, `qwen4-35b-iq8r-2card`, `qwen4-35b-iq8r-df2-2card` (2, recommended), `qwen4-35b-iq4r-2card` (2) |
| EmbeddingGemma 2, Qwen3-ASR 1.7B, Nemotron 3.5 Rerank 8B | **Qualified** | `embeddinggemma2-1card`, `qwen3-asr-1card`, `nemotron-rerank-1card` (1) |
| SDXL base 1.0, Qwen-Image 2.1 IQ8R | **Qualified** for generation | `sdxl-1card`, `qwen-image-1card` (1) |
| Ideogram 4.6 Dev IQ8R-V4 | **Qualified** for generation and one-reference editing | `ideogram-46-dev-iq8r-v4-1card` (1) |
| FLUX.3 [klein] IQ8R, Krea 2 Turbo IQ8R | **Preview** | `flux3-klein-1card`, `krea2-turbo-1card` (1) |
| Muse Glimmer 30B IQ8R + DFlash | **Preview** | `muse-glimmer-30b-2card` (2, recommended) |
| Muse Glimmer 1.5 30B KTQ-v1 m500 and h650 + DFlash2 | **Preview** | `muse-glimmer-1.5-30b-ktq-1card` (1), `muse-glimmer-1.5-30b-ktq-2card` (2) |
| Muse Glimmer 1.5 30B KTQ-v1 h700 + DFlash2 | **Preview** | `muse-glimmer-1.5-30b-ktq-2card-h700` (2) |
| Muse Glimmer 1.5 30B KTQ-v1 M555 + DFlash2 | **Preview** | `muse-glimmer-1.5-30b-ktq-2card-m555` (2) |
| Muse Glimmer 1.5 30B KTQuant v2.2 M595 + DFlash2 | **Preview** | `muse-glimmer-1.5-30b-ktq-1card-m595` (1, recommended), `muse-glimmer-1.5-30b-ktq-2card-m595` (2, recommended) |
| Muse Glimmer 1.5 30B KTQuant v2.3 M595 + DFlash2 | **Preview** | `muse-glimmer-1.5-30b-ktq-1card-m595-v23` (1), `muse-glimmer-1.5-30b-ktq-2card-m595-v23` (2) |
| Muse Glimmer 1.5 30B IQ8R + DFlash2 | **Preview** | `muse-glimmer-1.5-30b-2card` (2) |
| [Muse Glimmer 1.5 30B QAD IQ4R-V4 + DFlash2](win/SUPPORT.md#muse-glimmer-15-30b-qad-iq4r-v4) | **Runs** on one 32 GB card | `muse-glimmer-1.5-30b-qad-iq4r-1card` (1) |
| Muse Glimmer 1.5 30B U5 + DFlash2 | **Preview** | `muse-glimmer-1.5-30b-u5-1card` (1) |
| LTX-2.5 distilled IQ8R | **Qualified** for standalone jobs with `h264_mf` | `ltx-2.5-1card` (1) |
| DeepSeek-V4.1-Flash-1214 (IQR-V4 u2fast) | **Runs** with one process per card. [TP4 settings and measurements](win/SUPPORT.md#deepseek-v41-flash-1214-iqr-v4-u2fast). Threaded profile unverified | `deepseek41-4card-wave4` (4), `deepseek41-4card-heat36` (4), `deepseek41-4card-pool36` (4), `deepseek41-2card` (2), `deepseek41-2card-oneproc` (2) |
| Hy4.1 Flash INT4 with DFly2.1 | **Preview** | `hy41-4card` (4) |
| [Hy4.1 Flash IQR-V4 4.66 bpw V2](win/SUPPORT.md#hy41-flash-iqr-v4) | **Preview** | `hy41-iqr-4card` (4, recommended) |
| Hy4.1 Flash KTQ M350 | **Preview** | `hy41-ktq-2card` (2, recommended), `hy41-ktq-4card` (4) |
| Hy4-flash EXL3-V3 m410 and m300 | **Preview** | `hy4-4card-m410` (4); `hy4-2card-m300` (2), `hy4-2card-m300-batch2048` (2, smaller prefill batches) |
| Hy4-flash IQR-V4 u3 and u4 | **Preview** | `hy4-4card-dfly-u4` (4); `hy4-2card` (2) |
| ERNIE-5.5-Flash-Preview | **Preview**, four cards only | `ernie55-4card-ppc` (4, one process a card, faster), `ernie55-4card` (4); runs as its own server, not in the Sandbox |
| ERNIE-5.5-Flash-Preview IQ3R-S + DSpark | **Preview**, four cards only | `ernie55-4card-iq3rs-ppc-dspark` (4, one process a card, recommended), `ernie55-4card-iq3rs-dspark` (4, one process); runs as its own server, not in the Sandbox |
| ERNIE-5.5-Flash-Preview, eniga's IQR-V4 | **Preview**, two cards | `ernie55-2card-iqr` (2, one process, DSpark on, recommended). Requires eniga's `ernie55-chat-template.jinja`. Use a separate server outside the Sandbox |
| ERNIE-5.5-Flash-Preview, Changlang1's u21 | **Preview**, two cards | `ernie55-u21-2card` (2, one process, DSpark on); runs as its own server, not in the Sandbox |
| GLM-5.3-Flash IQR-V4 | **Preview**, four cards only | `glm53-flash-4card-ppc-decode-mtp` (4, native MTP and pictures), `glm53-flash-4card-ppc-decode` and `glm53-flash-4card-ppc` (4, pictures in RAM), `glm53-flash-4card` (4, vision on the cards) |
| GPT-OSS 120B IQ4R-V4 | **Preview** on four cards | `gpt-oss-120b-iq4r-v4-4card` (4, recommended, 32K context and Harmony tools) |
| Mistral Medium 3.5 128B Q4_K_M and Q4_K_S + EAGLE | **Preview**, four cards only | `mistral-medium-35-4card`, `mistral-medium-35-4card-eagle`, `mistral-medium-35-4card-q4ks-eagle`, `mistral-medium-35-4card-vision` (4) |
| Ministral 3 3B Instruct bf16 (converted yourself) | **Runs** | `ministral3-3b-1card` (1) |
| Swift-1.5-Qwen3.8-Flash-Next (frank8465's `-tier-l`, `-tier-s`) | **Not run**: not yet tested on Windows | none |
| Other upstream models | **Not run** | none |

</details>

## Deprecated and unsupported models

If the launcher rejects an old model, check the [replacement list](win/SUPPORT.md#deprecated-and-unsupported-models)
and [unsupported layouts](win/SUPPORT.md#not-supported-and-refused). Keep the original
file until you have a working replacement. Changing a filename cannot change its format.

## About this fork

Brilliance integrates [Radiance](RADIANCE-README.md) on
Windows with a native HIP backend, Windows process and memory management, and
clients for local use. The [upstream README](RADIANCE-README.md) covers Linux.
Use the [Windows support guide](win/SUPPORT.md#upstream-features) to check a feature here.

## How it's built

Desktop and `Brilliance Server.cmd` ask the same Python code to resolve the
profile, model files and provider. The native server applies the memory budget,
loads the model and handles API requests. With one process per card, the
coordinator still exposes one API to clients. [Windows core](docs/WINDOWS-CORE.md)

<details>
<summary>Source tree and component ownership</summary>

### Where the code lives

The runtime is part of **Windows Core**, which also includes the launcher, services and
packaging. The four parts below group files by who maintains them.

| Part | What it is | Where |
| --- | --- | --- |
| **Windows Desktop App** | Models and local server controls, µPi chat and, in Full, BetterBench. Desktop starts models through the same launcher as the command line. | `win/app/`, `win/dashboard/` |
| **Plugins** | Separate projects, each in its own folder with the upstream's own layout and an `UPSTREAM.md` naming its source and base. They are DLL plugins (such as KTQ), private source overlays that replace internal kernels (ERNIE, Qwen4), or static extensions (the PP2×TP2 pipeline). A plugin uses the plugin SDK or its declared overlay, never another plugin. | `plugin/<project>/` |
| **Windows Core** | Everything Brilliance owns on Windows: the platform layer, the HIP device backend, the multi-card collective transport, the host and pinned-memory budget, one process per card, client behaviour in the API server, the plugin SDK check (Brilliance SDK ABI beside Radiance's), the launcher, profiles, packaging, and build wiring. [Windows Core](docs/WINDOWS-CORE.md) | `win/`, `core/ppc/`, `abi/brl_plugin_sdk.h`, parts of `libr4d/` and `core/server/` |
| **Radiance Core** | Upstream Radiance's portable engine, model architectures, kernels and the Sandbox web client, on upstream's own paths. Windows changes to these files are kept small, and each has a reason and a test. | `core/`, `arch/`, `kernelcommon/`, `lib*/`, `dashboard/` |

</details>

## Feature parity

[Windows coverage](win/SUPPORT.md#upstream-features) lists API features, model
limitations and Windows-specific behavior. See the [client guide](win/SERVER.md#connect-a-client)
before porting a configuration from Linux.

## From Brilliance 0.2.2

Keep the old installation separate. Containers from the [archived project](https://codeberg.org/Dad_Vibes/Brilliance)
need replacements. Start with a shipped YAML profile and check the result
with `-Check` before moving your client or service.

## Dependencies

### What you need to run it

Both editions bundle the serving runtime, Python management commands and FFmpeg.
Full adds Desktop and model tools. Its bundled Python can list recipes and
export merged checkpoints. To fold a LoRA adapter, use a separate Python
environment with torch and safetensors. See [export options](REFERENCE.md#rad-export-a-fine-tunes-output-to-a-rad).
See [requirements](#1-requirements), [third-party components](win/licenses/THIRD-PARTY.md)
and the [engine notices](NOTICE).

## RDNA 3 on Windows

For GPU acceleration on one of the cards below, [download the source ZIP](https://github.com/adamczhang/Brilliance/archive/refs/tags/v2026.12.31.zip)
and extract it into a new folder. Keep it separate from any other Brilliance installation.
If you already have this release's source, skip the download. Check the
[build prerequisites](docs/WINDOWS-CORE.md#what-you-need-to-build-from-source) and
[card-specific test results](win/SUPPORT.md#windows-and-gpu-requirements).

| Desktop Radeon | Build target |
|---|---|
| RX 7900 XTX, RX 7900 XT or RX 7900 GRE | `gfx1100` |
| RX 7800 XT or RX 7700 XT | `gfx1101` |
| RX 7600, RX 7600 XT or RX 7650 GRE | `gfx1102` |

Open PowerShell in the extracted folder that contains `win`. This example uses
an RX 7800 XT. Set `$chip` to your row before running the commands. Setup downloads
the pinned dependencies after you install the prerequisites. Stop if any command fails.

```powershell
$chip = 'gfx1101'
.\win\setup.ps1 -GpuTarget $chip
.\win\build.ps1 -Flavor hip -GpuTargets $chip
.\win\serve.cmd -ListProfiles
```

The last command lists profiles offline. It does not test GPU inference.
Run from this source folder with `.\win\serve.cmd`. Skip the packaging step.
Choose a single-card profile that fits your VRAM and supports RDNA 3.
Keep RDNA 4 plugins out of this build. If you prefer to skip compilation,
the [CPU preview](#serving-on-the-cpu) is available in the Windows packages.

### RX 7900 source build

See the [single-card build and driver notes](docs/WINDOWS-CORE.md#rx-7900-source-build)
before building for `gfx1100`.

## Building from source

[Windows setup and build steps](docs/WINDOWS-CORE.md#building-from-source) ·
[Build and tool reference](REFERENCE.md#building-from-source) ·
[Windows implementation](docs/WINDOWS-CORE.md)

## Specialist tasks

- [Automate a local server](win/AGENT-INSTRUCTIONS.md) or [install a service](win/SERVER.md#installing-a-service).
- [NemoChonk](docs/NEMOCHONK.md), [Looper](docs/LOOP.md) and [HC-Cascade](docs/HC-CASCADE.md) cover model-specific setup.
- [Validate a consumer Radeon card](win/rdna4/VALIDATE-RDNA4.md) or [collect stack traces](win/TROUBLESHOOTING.md#stalls-and-crashes).

## Release history

[Read earlier releases](HISTORY.md) for dated changes and measurements.

## Licence and credits

Brilliance is a fork of [Radiance](RADIANCE-README.md), the C++/HIP inference engine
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

[Detailed licensing and project credits](LICENSING.md) cover the engine,
plugins and media components. Check the [model licences](win/model-licenses/index.md)
and [terms of use](win/TERMS-OF-USE.md) before sharing a server.

### H.264

See [encoder and decoder terms](LICENSING.md#h264) and
[third-party notices](win/licenses/THIRD-PARTY.md#h264).

## Radiance and plugin developers

The original upstream references point to `https://codeberg.org/StillDeadcode/radiance`.
Use the included [upstream README](RADIANCE-README.md) for the project record.
Upstream pull request numbers below refer to that repository.

Thank you to the developers whose Radiance engine and plugin projects Brilliance brings to Windows.
[Licence and credits](#licence-and-credits) has the details and licences.

| Developer | Project |
| --- | --- |
| **StillDeadcode** | Created [Radiance](RADIANCE-README.md), the engine, kernels, model plugins and `.rad` format Brilliance is built on. [Support Radiance on Patreon](https://patreon.com/StillDeadCode). |
| <a href="https://github.com/Code000-211"><img src="https://github.com/Code000-211.png?size=80" width="40" height="40" alt=""><br>Code000-211</a> | [RadianceHy4Flash](https://github.com/Code000-211/RadianceHy4Flash), [RadianceErnie55](https://github.com/Code000-211/RadianceErnie55), [RadianceQwen4](https://github.com/Code000-211/RadianceQwen4) and [RadianceOpenCast](https://github.com/Code000-211/RadianceOpenCast). |
| <a href="https://codeberg.org/hazyumps"><img src="https://codeberg.org/hazyumps.png" width="40" height="40" alt=""><br>hazyumps</a> | [radiance, branch `mistrallarge5`](https://codeberg.org/hazyumps/radiance/src/branch/mistrallarge5): the NemoChonk plugin's kernels. |
| <a href="https://codeberg.org/hugypufy"><img src="https://codeberg.org/hugypufy.png" width="40" height="40" alt=""><br>hugypufy</a> | [radiance, branch `pp2xtp2`](https://codeberg.org/hugypufy/radiance): the PP2×TP2 pipeline. |
| <a href="https://codeberg.org/keptn42"><img src="https://codeberg.org/keptn42.png" width="40" height="40" alt=""><br>keptn42</a> | [radiance-ktq](https://git.radiance.stilldeadco.de/ktquant/radiance-ktq): the KTQ kernels and architecture plugins. |
| <a href="https://github.com/Pearcenator"><img src="https://github.com/Pearcenator.png?size=80" width="40" height="40" alt=""><br>Pearcenator</a> | [RadianceDeepSeek41](https://github.com/Pearcenator/RadianceDeepSeek41): the DeepSeek V4.1 RDNA4 prefill kernels. [RadianceTP4-Lab](https://github.com/Pearcenator/RadianceTP4-Lab): the NemoChonk Flash 422B IQ3R plugin and expert swap controls. |

## Contributors

Thank you to everyone who helped bring Brilliance to Windows. Our release snapshots capture only part of that work.

### Patches and ports

| Contributor | Contribution |
| --- | --- |
| William (win-host) | Discovered and isolated the Windows slowdown when the device arena used system RAM. Contributed the original Apache-2.0 patch to reserve the arena before the large memory pools and suggested the residency diagnostic. |
| <a href="https://github.com/magiccodingman"><img src="https://github.com/magiccodingman.png?size=80" width="40" height="40" alt=""><br>magiccodingman</a> | Published the [QAD IQ4R-V4 conversion](https://huggingface.co/magiccodingman/Muse-Glimmer-1.5-30B-INT4-QAD-IQR-V4/tree/c35045ed934d625d2cd12712ba92fff1dea16952) of Meta's Muse Glimmer 1.5 INT4 model and assistant. Brilliance reads the packed weights with its own implementation. |
| <a href="https://github.com/jazzatar"><img src="https://github.com/jazzatar.png?size=80" width="40" height="40" alt=""><br>jazzatar</a> | Contributed RX 7800 XT setup support, hardware testing and the two-request Qwen4 35B DFlash2 profile in [PR #69](https://github.com/adamczhang/Brilliance/pull/69). |
| <a href="https://github.com/randyjtw"><img src="https://github.com/randyjtw.png?size=80" width="40" height="40" alt=""><br>randyjtw</a> | Fixed tool requests that failed when a JSON Schema used bare `true` to allow any value. [PR #60](https://github.com/adamczhang/Brilliance/pull/60) |
| <a href="https://github.com/Spizzerp"><img src="https://github.com/Spizzerp.png?size=80" width="40" height="40" alt=""><br>Spizzerp</a> | Published the [Muse Glimmer parser patches](https://github.com/Spizzerp/muse-glimmer-1.5-r9700-radiance/tree/60c3f51bdf233ab77c4d7ac6362233e4d373e0af/patches) used here for missing recipients and repeated message markers. |
| <a href="https://github.com/a935027590"><img src="https://github.com/a935027590.png?size=80" width="40" height="40" alt=""><br>a935027590</a> | Contributed experimental RX 7900 builds, Qwen4 DFlash2 kernels, RDNA3 attention optimizations and RX 7900 XT operator tests. Validated the integrated RDNA3 kernels on the published 2026.12.18-r2 source. [PR #32](https://github.com/adamczhang/Brilliance/pull/32) · [PR #40](https://github.com/adamczhang/Brilliance/pull/40) · [r2 check](https://github.com/adamczhang/Brilliance/pull/40#issuecomment-7860402983) |
| <a href="https://github.com/brianfu9"><img src="https://github.com/brianfu9.png?size=80" width="40" height="40" alt=""><br>brianfu9</a> | Added a newer MSVC 14.x fallback for missing 14.51 (0.3.1). [PR #2](https://github.com/adamczhang/Brilliance/pull/2) |
| <a href="https://github.com/coldslaw1"><img src="https://github.com/coldslaw1.png?size=80" width="40" height="40" alt=""><br>coldslaw1</a> | Added the RX 9060 target and validated it on a 9060 XT (0.4.5). [#18](https://github.com/adamczhang/Brilliance/issues/18) · [PR #19](https://github.com/adamczhang/Brilliance/pull/19) · [#20](https://github.com/adamczhang/Brilliance/issues/20) |
| <a href="https://github.com/ldissing"><img src="https://github.com/ldissing.png?size=80" width="40" height="40" alt=""><br>ldissing</a> | Weighted dashboard mean speed by output tokens (0.3.2). [PR #3](https://github.com/adamczhang/Brilliance/pull/3) |
| <a href="https://github.com/Rico1911"><img src="https://github.com/Rico1911.png?size=80" width="40" height="40" alt=""><br>Rico1911</a> | Tested Qwen4 on two R9700s and ported memory and DFlash2 fixes adopted from upstream #917 and #882. Proposed async vision and IQ8R docs. [#8](https://github.com/adamczhang/Brilliance/issues/8) · [PR #9](https://github.com/adamczhang/Brilliance/pull/9) · [PR #10](https://github.com/adamczhang/Brilliance/pull/10) · [PR #11](https://github.com/adamczhang/Brilliance/pull/11) · [PR #12](https://github.com/adamczhang/Brilliance/pull/12) |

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
| <a href="https://github.com/satorill"><img src="https://github.com/satorill.png?size=80" width="40" height="40" alt=""><br>satorill</a> | Shared Qwen4 IQ8R benchmarks and memory limits on RX 9070 XT in [Discussion #55](https://github.com/adamczhang/Brilliance/discussions/55). Contributed RX 7650 GRE detection and tested MiniCPM5-2B on an 8 GB card with a Windows gfx1102 source build and a custom 6,656 MiB GPU budget in [#73](https://github.com/adamczhang/Brilliance/pull/73). |
| <a href="https://github.com/leo-3889"><img src="https://github.com/leo-3889.png?size=80" width="40" height="40" alt=""><br>leo-3889</a> | Proposed a KTQ r0.7.5 update in [#56](https://github.com/adamczhang/Brilliance/pull/56). Brilliance integrated the later KTQ updates separately. |
| <a href="https://github.com/timharry"><img src="https://github.com/timharry.png?size=80" width="40" height="40" alt=""><br>timharry</a> | Validated 2026.12.20 on an RX 9070 XT that also drives the display. [#51](https://github.com/adamczhang/Brilliance/issues/51) |
| <a href="https://github.com/bulletenator"><img src="https://github.com/bulletenator.png?size=80" width="40" height="40" alt=""><br>bulletenator</a> | Reported the Bailing plugin target mismatch on an RX 9060 XT and helped improve the device test report. [#58](https://github.com/adamczhang/Brilliance/issues/58) |
| <a href="https://github.com/twistedgrim"><img src="https://github.com/twistedgrim.png?size=80" width="40" height="40" alt=""><br>twistedgrim</a> | Verified both Bailing GPU targets and the device test on an RX 9060 XT with 2026.12.25. [#58](https://github.com/adamczhang/Brilliance/issues/58) |
| <a href="https://github.com/MoYasser"><img src="https://github.com/MoYasser.png?size=80" width="40" height="40" alt=""><br>MoYasser</a> | Tested four active request slots on an RX 9070 XT and shared the configuration and screenshots. [#63](https://github.com/adamczhang/Brilliance/issues/63) |
| <a href="https://github.com/nijikadeer"><img src="https://github.com/nijikadeer.png?size=80" width="40" height="40" alt=""><br>nijikadeer</a> | Documented a Microsoft Defender quarantine during the 2026.12.24 update. [#59](https://github.com/adamczhang/Brilliance/issues/59) |
| <a href="https://github.com/GONZO304"><img src="https://github.com/GONZO304.png?size=80" width="40" height="40" alt=""><br>GONZO304</a> | Reported slower Qwen4 replies on RX 9070 XT and [timed five consecutive requests](https://github.com/adamczhang/Brilliance/issues/65#issuecomment-8137045148). |
| <a href="https://github.com/Phoenix1x"><img src="https://github.com/Phoenix1x.png?size=80" width="40" height="40" alt=""><br>Phoenix1x</a> | Reported that greedy DFlash2 decoding verified only one draft token at a time on an RX 7900 GRE. [#61](https://github.com/adamczhang/Brilliance/pull/61) |
| **[freqmodn](https://huggingface.co/freqmodn)** | Provided the [`nemotronnano` architecture patch](https://huggingface.co/freqmodn/Cascade-3-30B-A3B-rad-iq4r-v4/blob/c855816b5f35db4e4b1f42df4000122fa40307c3/0001-Adjustments-to-run-nvidia-Nemotron-Labs-Cascade-3-30.patch) and the [IQ4R-V4 conversion](https://huggingface.co/freqmodn/Cascade-3-30B-A3B-rad-iq4r-v4/tree/c855816b5f35db4e4b1f42df4000122fa40307c3) used for Nemotron Cascade 3 on Windows. |
| **[Pearcenator](https://huggingface.co/Pearcenator)** | Provided the [1214 model, expert recording and Wave 4 patch](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD/tree/cd73f9f5c06d1c2306aa2d1e39595fd897af76db) used for the Windows DeepSeek port and the [RDNA4 prefill kernels](https://github.com/Pearcenator/RadianceDeepSeek41). |
| **[Roberto Franchetti](https://www.linkedin.com/in/roberto-franchetti-3a442135)** | Has tested Brilliance on four R9700s since the first release. His [NemoChonk Flash tests](docs/NEMOCHONK.md#flash-startup-and-picture-follow-ups) showed how Windows commit headroom affected 512K startup. His comparison of `exact` and `nearest` with the same picture and questions led to a fix that lets `nearest` reuse more pictures on follow-up turns. His earlier runs found the per-process pinned-memory rule behind Brilliance's memory budget: one process pinned 120 GiB with one card, 72 with two and 36 with four. They also helped trace a pinned-memory limit to the iGPU (0.2). Tested DeepSeek 1214 pool sizes on four cards and reviewed the Windows port for 2026.12.18. His tests showed that the 36 GiB pool with heat keeps routed experts in VRAM or pinned RAM. Reported the refused start that now names other programs' VRAM, and reran bakon1 and Muse Glimmer 1.5. Converted Muse Glimmer 1.5 and NemoChonk Nano on Windows with rad-convert, which found three Nano gaps fixed in 2026.12.20: the `--max-spec 2` needed to keep the MTP head, the tokenizer converter missing from the Windows package, and IQ8R files limited to one or two cards. |

### Bug reports and diagnostics

| Contributor | Contribution |
| --- | --- |
| <a href="https://github.com/FasterDEV"><img src="https://github.com/FasterDEV.png?size=80" width="40" height="40" alt=""><br>FasterDEV</a> | Reported that turning thinking off gave Muse Glimmer 1.5 KTQ its most reasoning, with a seven-row measurement table, in [#50](https://github.com/adamczhang/Brilliance/issues/50). [Retested the fix](https://github.com/adamczhang/Brilliance/issues/50#issuecomment-7984400814) in 2026.12.22. |
| <a href="https://github.com/Astorot"><img src="https://github.com/Astorot.png?size=80" width="40" height="40" alt=""><br>Astorot</a> | Reported repeated Glimmer tool names and supplied a redacted example of a dropped parallel call in [#49](https://github.com/adamczhang/Brilliance/issues/49). |
| <a href="https://github.com/mat82429"><img src="https://github.com/mat82429.png?size=80" width="40" height="40" alt=""><br>mat82429</a> | Reported a Nano MTP load failure with a stock Radiance conversion in [#48](https://github.com/adamczhang/Brilliance/issues/48) and Glimmer screenshot reuse in [#62](https://github.com/adamczhang/Brilliance/issues/62). |
| <a href="https://github.com/765pro72"><img src="https://github.com/765pro72.png?size=80" width="40" height="40" alt=""><br>765pro72</a> | Reproduced the elevated cache ownership failure and independently supplied a fix for [#46](https://github.com/adamczhang/Brilliance/issues/46). Proposed HIP copy, KV residency and eviction fixes for RX 9070 XT memory pressure. Requested adaptive VRAM, on-demand vision and separate reasoning temperature. [#34](https://github.com/adamczhang/Brilliance/issues/34) · [#42](https://github.com/adamczhang/Brilliance/issues/42) |
| <a href="https://github.com/codeon89"><img src="https://github.com/codeon89.png?size=80" width="40" height="40" alt=""><br>codeon89</a> | Narrowed down a VRAM accounting regression across R9700 releases and [confirmed the fix with the original configuration](https://github.com/adamczhang/Brilliance/issues/30#issuecomment-7836338298). [#30](https://github.com/adamczhang/Brilliance/issues/30) |
| <a href="https://github.com/driftingkiwi"><img src="https://github.com/driftingkiwi.png?size=80" width="40" height="40" alt=""><br>driftingkiwi</a> | Flagged missing i4r and i6r KV docs and shared Windows i4r results. [#14](https://github.com/adamczhang/Brilliance/issues/14) |
| <a href="https://github.com/gpe3169"><img src="https://github.com/gpe3169.png?size=80" width="40" height="40" alt=""><br>gpe3169</a> | Reported how Qwen4 behaved at startup and under sustained load on an RX 9070 XT. [#38](https://github.com/adamczhang/Brilliance/issues/38) · [#39](https://github.com/adamczhang/Brilliance/issues/39) · Supplied a separate [Linux Radiance page fault report](https://github.com/adamczhang/Brilliance/issues/68). |
| <a href="https://github.com/lmartinking"><img src="https://github.com/lmartinking.png?size=80" width="40" height="40" alt=""><br>lmartinking</a> | Reported the [Qwen4 download overflow](https://github.com/adamczhang/Brilliance/issues/67) and confirmed that 64-bit arithmetic worked locally. |
| <a href="https://github.com/murillojndem"><img src="https://github.com/murillojndem.png?size=80" width="40" height="40" alt=""><br>murillojndem</a> | Reported the Windows conversion memory growth in [Discussion #21](https://github.com/adamczhang/Brilliance/discussions/21#discussioncomment-20577552). Reported and measured a Qwen4 IQ3R-S first-token collapse on RX 7900 XT, leading to the RDNA3 QSA value guard, and confirmed the guard on that card. Tested it there (BF16, i8 and i4r non-finite at context 3001 before it and passing with it, 78,125 mask cases, collapses from 18 of 48 to 0 of 48, 63 clean OpenCode requests) and sent the same change as PR #45, which is included. Found why the RX 7900 source build had failed since 2026.12.20 and fixed it in PR #52, which is included, with a head-ratio limit on the RDNA3 fp8 attention rows and two RDNA3 test fixes (all 107 sampler cases pass on their RX 7900 XT). Contributed the RX 7900 XT profile `ds-v4-pro-qwen35-9b-heretic-1card` with its container and measurements in PR #53, which is included. [#44](https://github.com/adamczhang/Brilliance/issues/44) · [confirmation](https://github.com/adamczhang/Brilliance/issues/44#issuecomment-7874807350) · [#45](https://github.com/adamczhang/Brilliance/pull/45) · [#52](https://github.com/adamczhang/Brilliance/pull/52) · [#53](https://github.com/adamczhang/Brilliance/pull/53) |
| <a href="https://github.com/pppetroff"><img src="https://github.com/pppetroff.png?size=80" width="40" height="40" alt=""><br>pppetroff</a> | Compared antivirus scans and submitted the ZIP detection to Elastic. [#7](https://github.com/adamczhang/Brilliance/issues/7) |
| <a href="https://github.com/TANGyAAAA"><img src="https://github.com/TANGyAAAA.png?size=80" width="40" height="40" alt=""><br>TANGyAAAA</a> | Traced Claude Code failures to tool references and grammar masks. Verified fixes in 2026.12.14. [#23](https://github.com/adamczhang/Brilliance/issues/23#issuecomment-7677404265) · [#26](https://github.com/adamczhang/Brilliance/issues/26) |

### Feature requests and community feedback

| Contributor | Contribution |
| --- | --- |
| <a href="https://github.com/nawoa"><img src="https://github.com/nawoa.png?size=80" width="40" height="40" alt=""><br>nawoa</a> | Requested independent sliding-window and global cache precision for Glimmer 1.5. [#64](https://github.com/adamczhang/Brilliance/issues/64) |
| <a href="https://github.com/Channel007"><img src="https://github.com/Channel007.png?size=80" width="40" height="40" alt=""><br>Channel007</a> | Proposed [independent updates](https://github.com/adamczhang/Brilliance/discussions/66) and shared priorities for [expert streaming and model support](https://github.com/adamczhang/Brilliance/discussions/70). |
| <a href="https://github.com/AlexBar"><img src="https://github.com/AlexBar.png?size=80" width="40" height="40" alt=""><br>AlexBar</a> | Requested Qwen4-35B-A3B and identified Windows port requirements. [#6](https://github.com/adamczhang/Brilliance/issues/6) |
| <a href="https://github.com/felikcat"><img src="https://github.com/felikcat.png?size=80" width="40" height="40" alt=""><br>felikcat</a> | Proposed the Desktop profile picker for unmatched local models. [#31](https://github.com/adamczhang/Brilliance/issues/31) |
| <a href="https://github.com/huangguanguan2021"><img src="https://github.com/huangguanguan2021.png?size=80" width="40" height="40" alt=""><br>huangguanguan2021</a> | Requested RX 7900 XT support. [Discussion #21](https://github.com/adamczhang/Brilliance/discussions/21#discussioncomment-20359619) |
| <a href="https://github.com/imniko"><img src="https://github.com/imniko.png?size=80" width="40" height="40" alt=""><br>imniko</a> | Shared RX 9070 gaming GPU feedback on Windows. [#18](https://github.com/adamczhang/Brilliance/issues/18#issuecomment-7617282305) |

For the people and projects behind Radiance, the plugins, models and tools, see [Licence and credits](#licence-and-credits).

[Back to the top](#brilliance)
