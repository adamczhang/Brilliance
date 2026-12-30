# Brilliance licensing and attribution

[Back to Brilliance](README.md#licence-and-credits)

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
- **H.264:** what ships and what does not is in [H.264](#h264) below.
- **Model weights** are not covered by these licences: each keeps the licence of the model it was converted
  from. [Model licences](win/PREVIEW.md#model-licences), lists the served models' licences.
  - **LTX-2.5 (video)** is under Lightricks' LTX-2.x Community License Agreement. Its Hugging Face repository
    is gated: each user accepts the licence there with their own account.
  - Entities with US$10M or more a year in revenue need a paid licence from Lightricks for any use other than
    a Non-Commercial Purpose.
  - Its use restrictions (section 4 and Attachment A) cover the videos too, and must be passed on to anyone
    you serve.
  - Generated videos must be disclosed as machine generated. Brilliance marks each MP4 so in its metadata;
    keep that marking.
  - [win/TERMS-OF-USE.md](win/TERMS-OF-USE.md), the template the server shows at `/terms`, carries the use
    restrictions to pass on ([Serve the local network](README.md#7-serve-the-local-network)).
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
  `nemochonk_ktq`, `hyv4flash_ktq`, `libr4d_hy4flash`, `libr4d_heph`, `libr4d_museglimmer`, `libr4d_nemochonk`, `libr4d_bailing`) come from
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
- **The Muse Glimmer 1.5 containers** are
  **KTQuant**'s (v2.2 and v2.3 M595), **keptn**'s (KTQ-v1 m500, M555 and h650), **Danielkgr**'s (IQ8R) and **Tangenius**'s (U5).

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
  encoders, including for the first frame of image-to-video jobs. Single-card LTX-2.5 jobs are
  qualified with `h264_mf`. The unqualified `h264_amf` uses the first display adapter Windows lists.
  On a system with integrated AMD graphics, this can be the integrated GPU.
- **Speech synthesis (TTS) is not supported** on Windows. Its endpoint answers 501. Music
  generation, which shares that endpoint, is not served either (no model yet); it writes WAV
  or raw PCM and needs no encoder.
- **Decoding H.264 input** (video sent in requests) uses FFmpeg's built-in decoder. H.264 decoding is
  patent-encumbered, and no H.264 patent licence is supplied.
- **FFmpeg source and libraries.** The app includes the FFmpeg runtime. To rebuild it, follow
  [the build instructions](win/ffmpeg/) and use the [permanent FFmpeg 8.1.3 downloads](https://github.com/adamczhang/Brilliance/releases/tag/ffmpeg-8.1.3-win64-lgpl-20261118).
  The Windows ZIP contains the recipe and patches in `source\`. The `ffmpeg-n8.1.3.tar.gz`
  archive contains upstream FFmpeg source. Both downloads include SHA-256 checksums.

The Muse Glimmer tool framing changes incorporate 60k41p's Radiance patch (Radiance pull request 1562).
The cold token counts (Radiance pull request 1409) and
history and adapter cleanup (Radiance pull request 1544) come from Maxexcloo.
