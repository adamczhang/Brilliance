# Brilliance 2026.12.31 for Windows

## Quick start

Open `README.txt` in the extracted folder for the offline introduction.

- **Full** includes Desktop. Open `docs\DASHBOARD.md` ([Desktop guide online](https://github.com/adamczhang/Brilliance/blob/main/win/DASHBOARD.md)) or [troubleshoot startup](TROUBLESHOOTING.md#desktop-will-not-open-or-connect).
- **Full and Server** both let you [start a profile from PowerShell](SERVER.md#start-a-profile).

## The profiles

[Find a profile offline](SERVER.md#find-a-profile-offline) · [Save a default](SERVER.md#choose-cards-and-save-defaults)

[Models and memory](SUPPORT.md) · [Performance and tuning](PERFORMANCE.md)

## First requests

[First request](SERVER.md#check-a-request) · [Streaming, tools and media](SERVER.md#first-requests)

## Connecting a client

[Client setup](SERVER.md#connect-a-client) · [Network access](SERVER.md#serve-a-private-network)

## Known limits

[Known issues](TROUBLESHOOTING.md#known-issues) · [Updates and recovery](TROUBLESHOOTING.md#updates-and-recovery)

## Getting help

[Diagnostics and reports](TROUBLESHOOTING.md#diagnostics-and-support-reports)

## What is in this package

Open `README.txt` to identify the edition. Windows conversion runs on the CPU.
See `docs\REFERENCE.md` for `rad-convert` and `rad-export`.
Read `share\doc\radiance\third_party\THIRD-PARTY.md` for component notices.

### Model licences

Read `share\doc\radiance\model-licenses\index.md` and the repository terms
for the exact model, conversion and companion files before downloading,
redistributing or serving. The server publishes the texts at `/terms/licenses`.
For gated repositories, each user must accept the licence with their own
Hugging Face account and use their own `HF_TOKEN`. Brilliance cannot accept
terms for you.

The [terms template](TERMS-OF-USE.md#the-models-and-their-licences) lists
the licence and pass-through requirements for each model. Check these before
giving anyone else access.

- **Qwen3.8-Flash-Next** uses Qwen Community License 1.0. Read the model
  attribution thresholds and separate licensing rules for commercial model
  services and AI work assistants, including the internal-use exception.
- **Hy4 and Hy4.1 Flash** use Tencent Hy License 1.0. See its additional
  commercial terms for large model-as-a-service businesses.
- **SDXL** carries CreativeML Open RAIL++-M use restrictions. Include the
  applicable conditions in the terms for your users.
- **NemoChonk Nano and Flash** use the Mistral 5 Ecosystem Open-Weight
  License. Check the notice rules, separate commercial licence requirements
  and exemptions, especially for a model-as-a-service business or group
  revenue over US$1 billion in any consecutive 12 months.
- **NemoSand Nano** combines the Mistral 5 Ecosystem backbone, DeepSeek MIT
  table and RNA4219 MITNC-1.0 adapter. Read `/terms/licenses/nemosand`.
  Preserve the complete notice and Section 2 exclusion in
  `share\doc\radiance\third_party\NemoSand.LICENSE` with copies and derivatives.
- **Mistral Medium 3.5** uses a modified MIT licence. It grants no rights
  if your company or employer exceeded US$20 million in global consolidated
  revenue in the preceding month. Preserve the copyright and permission notices.
- **Muse Glimmer** carries Meta's usage policy alongside Apache 2.0.
  **Ideogram 4.6 Dev** has a non-commercial agreement with limited small-business
  use, redistribution conditions and an acceptable use policy.
- **LTX-2.5** makes the operator responsible for AI disclosure laws, including
  the EU AI Act and California AI Transparency Act. Keep disclosure, metadata,
  watermark and provenance features intact under section 6. Brilliance adds
  no visible watermark.
- **Qwen-Image** is for research or evaluation only. Export controls apply.
  A derived product cannot use “Qwen” as its main name. Pass on the licence
  and this notice with any copy.

  > Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) 2026 Hangzhou Tongyi Laboratory Technology Co., Ltd. All Rights Reserved.

- **FLUX.3** has a noncommercial licence with a commercial-output exception
  for qualifying users. **Krea 2** limits commercial use to qualifying users
  under its US$1 million annual revenue threshold. Include notices with redistributed
  copies. Their Qwen3-VL-4B text encoders use Apache 2.0.
- The LTX, FLUX, Krea, Qwen-Image, Hy4 and Mistral containers are third-party
  re-encodings. Their original makers have not endorsed these conversions.

### H.264

The package ships no H.264 encoder, including OpenH264 or x264. FFmpeg calls the
vendor-provided encoders through `h264_amf` in the AMD driver or `h264_mf`
in Windows Media Foundation. Their vendor licences cover output through
those encoders. Windows N editions need the Media Feature Pack for `h264_mf`.

FFmpeg's built-in decoder handles H.264 input. Decoding is patent-encumbered
and the package supplies no H.264 patent licence. Read the H.264 section of
`THIRD-PARTY.md` for the full terms. This guide is not legal advice.
