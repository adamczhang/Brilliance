# Third-party software in the Brilliance Windows package

This index records the third-party DLLs in the package's `bin\`, the evidence for what they
contain and the files that carry their licence terms and notices.

- **Where the files are.** In the package: `share\doc\radiance\third_party`, beside this file. In
  the source tree: `win\licenses`. The build adds two more texts from what it was built against:
  `ffmpeg.LICENSE.txt` (FFmpeg's LGPL-2.1 text, the FFmpeg zip's `LICENSE.txt`) and
  `amd_comgr.LICENSE.txt` (from the ROCm SDK, for packages with the HIP runtime). CPU-only
  packages carry the same source-tree notices and omit the HIP DLLs.
- **What is not here.** The engine's own third-party code (cpp-httplib, yyjson, llama.cpp and the
  rest) is named in `NOTICE`, one directory up, and its texts are beside this file too. The kernel
  libraries in `share\radiance\kernels` (`libr4d.dll`, `libgeneric.dll`, the Windows CPU kernels
  and the rest) are Radiance's own code under its Apache 2.0 `LICENSE` and `NOTICE`, except
  `ktqi.dll`, keptn42's radiance-ktq (the radiance-ktq section below).
- Standalone texts retain upstream's bytes. The notice files and the source table identify
  extracts and compilations of upstream licence comments. A text that refers to `COPYING` or
  `LICENSES/...` means the file the table lists under that upstream name.
- **Collected 2026-11-17**; the FFmpeg rows 2026-11-18, from the build of Brilliance's own
  FFmpeg (`win\ffmpeg\THIRD-PARTY-ffmpeg.md`). The last section records where each text was
  fetched and its SHA-256.

## The DLLs

| DLLs in `bin\` | What they are | Built from | Licence | Files |
|---|---|---|---|---|
| `amdhip64_7.dll` | AMD's HIP runtime (HIP 7.17.26434) | AMD's `rocm_sdk_core` 10.2.0 wheel, TheRock `9a27442c51d1857d642a0990bdd5de19a55226aa` and rocm-systems `43fa692e568e65a1fb84f2d1c74415b042839f10` | Component terms and Windows interop EULA below. The complete DLL's redistribution basis remains unresolved. | listed below |
| `rocm_kpack.dll` | ROCm's kernel-pack reader | the same wheel and commits (rocm-systems `shared/kpack`) | MIT, with BSL-1.0 and BSD-3-Clause parts | listed below |
| `amd_comgr.dll` | AMD's code-object manager | the same wheel, ROCm LLVM `bdc35841c97ff51400273b91d7bc05c96e19c2d9` | Apache-2.0 WITH LLVM-exception, legacy NCSA and linked component terms | `amd_comgr.LICENSE.txt` and the files below |
| `avcodec-62.dll`, `avformat-62.dll`, `avutil-60.dll`, `swresample-6.dll`, `swscale-9.dll` | FFmpeg 8.1.3, Brilliance's own build: decoding, the picture encoders, and H.264 only through the `h264_amf` and `h264_mf` wrappers (see "H.264") | `n8.1.3` (https://github.com/ffmpeg/ffmpeg/archive/n8.1.3.tar.gz) with vcpkg's `ffmpeg` port patches, built by `win\ffmpeg` (vcpkg registry tag 2026.07.29, MSVC 14.51.36231): `brilliance-ffmpeg-8.1.3-win64-lgpl-20261118.zip` | LGPL-2.1-or-later (configured without `--enable-gpl`, `--enable-nonfree` or `--enable-version3`; each DLL reports "LGPL version 2.1 or later") | `ffmpeg.LICENSE.txt`, `ffmpeg.SOURCE`, and the libraries below |
| `libomp.dll` | LLVM's OpenMP runtime | Visual Studio Build Tools 18 (`VC\Tools\Llvm\x64\bin`) | Apache-2.0 WITH LLVM-exception AND NCSA | `llvm-openmp.LICENSE` |
| `WebView2Loader.dll` | Microsoft WebView2 loader | Microsoft.Web.WebView2 1.0.2903.40, Windows x64 | BSD-3-Clause | `WebView2.LICENSE.txt`, `WebView2.NOTICE.txt` |
| `vcruntime140*.dll`, `msvcp140*.dll`, `concrt140.dll`, `vccorlib140.dll` | Microsoft's Visual C++ runtime | Visual Studio Build Tools 18 (`Microsoft.VC145.CRT`) | Visual Studio licence terms, Distributable Code | `msvc-runtime.NOTICE` |

The FFmpeg DLLs link no GCC, MinGW or winpthreads runtime. They import Windows system DLLs, the
Universal CRT and the VC++ runtime (`msvc-runtime.NOTICE`). Three more DLLs are loaded at run
time, and the package ships none of them: Media Foundation's `mfplat.dll` and `d3d11.dll`, which
come with Windows, and AMD's AMF runtime, `amfrt64.dll`, from the AMD driver. FFmpeg loads them
for the media paths built to use them: the two H.264 encoders and the AMF and D3D11 device
contexts those encoders open. Hardware decoding is configured out (`--disable-hwaccels`).

## Dashboard runtimes

The private CPython 3.13.18 runtime comes from Astral's python-build-standalone
20261026 Windows x64 install-only distribution. See `runtime/python/LICENSE.txt`
for the Python Software Foundation License and bundled component terms, including
Microsoft Distributable Code, and the notices under `runtime/python/tcl/` for Tk.
Goose ACP 1.62.0 for Windows x64 is covered by Apache-2.0 in `tools/goose/LICENSE.txt`.
The bundled WebView2 loader uses the installed Evergreen runtime or a private
Fixed Version runtime supplied by the user.

BetterBench 26.12.2.2 is bundled in private Python from commit
`a8269df081461ad1eb520660bbeaf259850614ca` under Apache-2.0. Its notice is
`betterbench.LICENSE`. NumPy 2.5.5 is the Windows x64 CPython 3.13 build.
Its BSD-3-Clause license and bundled notices are in `numpy.LICENSE.txt` and
the NumPy distribution metadata. The Windows NumPy binary includes BSD-licensed
OpenBLAS and LAPACK, GCC libgfortran under GPL-3.0-or-later with the GCC Runtime
Library Exception 3.1, and Microsoft Visual C++ Distributable Code.
The package manifest records the local wheel installation's RECORD hash.
[BetterBench source](https://github.com/GGZ14/BetterBench/tree/a8269df081461ad1eb520660bbeaf259850614ca) · [NumPy 2.5.5](https://pypi.org/project/numpy/2.5.5/) · [OpenBLAS](https://github.com/OpenMathLib/OpenBLAS/) · [GCC libgfortran](https://gcc.gnu.org/git/?p=gcc.git;a=tree;f=libgfortran)

## H.264

What ships and what does not:

- **No H.264 encoder implementation ships in Brilliance 0.4.1.** OpenH264 and x264 are not in
  the package; `avcodec-62.dll` holds none of OpenH264's `Wels*` symbols.
- **The bundled FFmpeg keeps exactly two H.264 encoders.** Both are thin wrappers that hand the
  work to an encoder its maker licenses; neither contains an H.264 encoder of its own.
  - `h264_amf`: AMD's hardware encoder, through AMF. The AMF runtime comes with the AMD driver,
    not with this package.
  - `h264_mf`: Windows' Media Foundation encoder. Windows "N" editions lack it unless Microsoft's
    Media Feature Pack is installed.
  - H.264 output goes only through these two, AMD's first by default (`core/mm/mp4.h`).
    `BRILLIANCE_H264_ENCODER` can restrict the choice to one of them or change their order, and
    refuses any other name; the engine takes no other H.264 encoder, even from a different FFmpeg.
- **What produces H.264.** Video generation (`/v1/videos`) writes its MP4s through them, and an
  image-to-video model's first frame goes through an H.264 round trip with the same two. Video
  generation is qualified on one card with `h264_mf`; `h264_amf` is not yet qualified. Speech synthesis (TTS) is not supported
  in 0.4.1, and music generation, which shares its route, is not served; music writes WAV or raw
  PCM itself and needs no encoder.
- **Who covers H.264 output.** H.264 output through `h264_amf` or `h264_mf` is covered by the
  licence terms of that encoder's vendor (AMD for AMF, Microsoft for Media Foundation), not by
  anything this project supplies. This describes how the package is put together; it is not legal
  advice from the project.
- **Why no H.264 encoder ships inside.** Cisco's royalty-free H.264 patent licence covers only
  the OpenH264 binaries Cisco builds and distributes, not OpenH264 compiled into another DLL.
  AMD's and Microsoft's encoders come licensed from their
  makers, so H.264 output goes only through them.
- **Decoding H.264 input** (video sent in requests) uses FFmpeg's built-in H.264 decoder. H.264
  decoding is patent-encumbered, and the package supplies no H.264 patent licence.
- **The source of the package's FFmpeg.** It is built with vcpkg from the recipe in the source tree's
  `win\ffmpeg\`, as a zip pinned by its SHA-256 (`win\setup.ps1`). The zip and FFmpeg's own
  `n8.1.3` source archive are assets of the 0.3.0-alpha.1 release
  (https://github.com/adamczhang/Brilliance/releases/tag/v0.3.0-alpha.1); `ffmpeg.SOURCE` has
  their addresses and SHA-256s. The recipe, the patches and those assets together meet the LGPL's
  source obligation for it.

## AMD ROCm Core SDK 10.2.0 artifacts

AMD published all three files in the Windows x64 wheel
`rocm_sdk_core-10.2.0-py3-none-win_amd64.whl` (SHA-256
`29bee175603f9fee6824027adf227a994be77e34d398f1700a817cbd17aa722f`). Brilliance stages them
byte-for-byte from the SDK. The hashes below are of the files the 10.2.0 wheels install
(computed 2026-12-01); no package manifest has staged them yet.
The PE files have no Authenticode signatures. The release tag, wheel pin, SDK's HIP version file
and COMGR version resource establish the vendor origin.
[AMD's wheel index](https://stable.repo.amd.com/rocm/core/whl-next/rocm-sdk-core/)
[AMD's TheRock 10.2.0 release](https://github.com/ROCm/TheRock/releases/tag/therock-10.2)

| File in `bin/` | Version | Bytes | SHA-256 |
|---|---|---:|---|
| `amdhip64_7.dll` | PE file and product 10.0.3686.0, HIP 7.17.26434 (`2a0e6e6771` in SDK HIP metadata; TheRock's manifest pins rocm-systems `43fa692e56`) | 17,352,192 | `1742ada70fb013062b062f03d7720e7bddcf42c548388d1bb07c32f9ad5f7b16` |
| `amd_comgr.dll` | PE file and product 3.5.0.0, commit `bdc35841c` in the version resource | 127,248,896 | `cddea6ccb87b6f2b03e8b718459529936d4c6a85284104a3d56eb3c6a3922189` |
| `rocm_kpack.dll` | kpack project 0.1.0, wheel 10.2.0. The DLL has no PE file or product version. | 182,784 | `7a490af934744f747fa43dc42e31e24def5f2c847d071be0993d53af3c982359` |

## Inside amdhip64_7.dll

The pinned TheRock Windows recipe selects CLR with PAL, HSA and HIPRTC, static ROCr
(`ROCR_DLL_LOAD=0`) and the `shared/amdgpu-windows-interop` inputs from rocm-systems
`43fa692e568e65a1fb84f2d1c74415b042839f10`. The DLL imports kpack and Windows DLLs.
CLR resolves COMGR at run time. The three AMD DLLs each have their own component terms.
[TheRock CLR recipe](https://github.com/ROCm/TheRock/blob/9a27442c51d1857d642a0990bdd5de19a55226aa/core/CMakeLists.txt)
[CLR's COMGR loader](https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/clr/rocclr/device/comgrctx.cpp)

| Component | Version or commit | Inside | Licence | Files here (upstream name) | Source |
|---|---|---|---|---|---|
| amdgpu-windows-interop (root terms for the Windows interop bundle) | `43fa692e568e65a1fb84f2d1c74415b042839f10` | inputs to amdhip64_7.dll | AMD Software End User License Agreement (LicenseRef-AMD-EULA) | `amdgpu-windows-interop.EULA` (`LICENSE`) | https://github.com/ROCm/rocm-systems/tree/43fa692e568e65a1fb84f2d1c74415b042839f10/shared/amdgpu-windows-interop |
| ELFIO (bundled in CLR, `rocclr/elf/elfio`) | `43fa692e568e65a1fb84f2d1c74415b042839f10` | amdhip64_7.dll | MIT | `elfio.NOTICE` (the licence comment of `elfio.hpp`) | https://github.com/ROCm/rocm-systems/tree/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/clr/rocclr/elf/elfio |
| HIP headers (HIP_COMMON_DIR) | `43fa692e568e65a1fb84f2d1c74415b042839f10` | amdhip64_7.dll | MIT | `hip.LICENSE` (`LICENSE.md`) | https://github.com/ROCm/rocm-systems/tree/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/hip |
| HIP runtime (CLR) | `43fa692e568e65a1fb84f2d1c74415b042839f10` | amdhip64_7.dll | MIT | `hip-clr.LICENSE` (`LICENSE.md`) | https://github.com/ROCm/rocm-systems/tree/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/clr |
| MetroHash (AMD's PAL copy) | `43fa692e568e65a1fb84f2d1c74415b042839f10` | amdhip64_7.dll | Apache-2.0 | `metrohash.LICENSE`, `metrohash.NOTICE` (source attributions) | https://github.com/ROCm/rocm-systems/tree/43fa692e568e65a1fb84f2d1c74415b042839f10/shared/amdgpu-windows-interop/pal/shared/metrohash |
| AMD PAL and DevDriver | AMD PAL `3a87fd5d`, static build `ac205ff` | amdhip64_7.dll | MIT text in PAL subtree. Terms for the prebuilt archives remain unresolved. | `pal.LICENSE` and `amdgpu-windows-interop.EULA` | https://github.com/ROCm/rocm-systems/commit/01b4b438400c5ca7b8d5c77c16ce96f9bfe5c631 |
| AMD HSA loader and code reader (`amdhsaloader`, `amdhsacode`) | same rocm-systems commit | amdhip64_7.dll | NCSA source comments | `amd-hsa-loader.NOTICE` | https://github.com/ROCm/rocm-systems/tree/43fa692e568e65a1fb84f2d1c74415b042839f10/shared/amdgpu-windows-interop/sc/HSAIL/ext |
| ELF Tool Chain libelf and bundled headers (`oclelf`) | same rocm-systems commit | amdhip64_7.dll | BSD-family source terms, including uthash | `interop-libelf.NOTICE` | https://github.com/ROCm/rocm-systems/tree/43fa692e568e65a1fb84f2d1c74415b042839f10/shared/amdgpu-windows-interop/hsail-compiler/lib/loaders/elf/utils |
| ROCT thunk (`hsakmt-staticdrm`) | same rocm-systems commit | amdhip64_7.dll | MIT and Nginx BSD-2-Clause notice | `roct-thunk.LICENSE` | https://github.com/ROCm/rocm-systems/tree/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/rocr-runtime/libhsakmt |
| AMD Windows kernel-mode interface (`wkmi.lib`) | AMD wkmi `bba4d0323bd9c2ebd86a7975709ac289e6b6007c`, Windows DVC object MD5 `f1a4636bfc6eadb6e9a20f9681bfff1c` | amdhip64_7.dll via ROCr/ROCT | MIT header. No independent binary grant identified for the archive. | `amdgpu-windows-interop.EULA`, `wkmi-header.NOTICE` | https://github.com/ROCm/rocm-systems/commit/289e4a39c6264e7c0d94cc309e2a9efc4915c5e0 |
| AMD RDF and zstd from PAL | public PAL counterpart documented below. Exact archive third-party revisions unresolved. | amdhip64_7.dll | MIT and BSD-3-Clause in the public counterpart | `pal-rdf.NOTICE`, `pal-zstd.LICENSE` | https://github.com/GPUOpen-Drivers/pal/tree/c5e800072a32f68b6ccc4422936d96167c6e0728/src/core/imported/rdf |
| ROCclr (part of CLR) | `43fa692e568e65a1fb84f2d1c74415b042839f10` | amdhip64_7.dll | MIT | `rocclr.LICENSE` (`LICENSE.md`) | https://github.com/ROCm/rocm-systems/tree/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/clr/rocclr |
| ROCr hsa-runtime subtree | `43fa692e568e65a1fb84f2d1c74415b042839f10` | amdhip64_7.dll | NCSA | `rocr-hsa-runtime.LICENSE` (`LICENSE.md`) | https://github.com/ROCm/rocm-systems/tree/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/rocr-runtime/runtime/hsa-runtime |
| ROCr / HSA runtime (compiled into CLR on Windows) | `43fa692e568e65a1fb84f2d1c74415b042839f10` | amdhip64_7.dll | NCSA | `rocr-runtime.LICENSE` (`LICENSE.txt`) | https://github.com/ROCm/rocm-systems/tree/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/rocr-runtime |

### PAL and other link inputs

The PAL CMake target offers 34 DVC-managed AMD Windows Release x64 archives to the linker.
Every pinned pointer matches AMD's import of PAL `3a87fd5d` and static build `ac205ff`. AMD later
reverted the update that would have switched these to PAL `7bd7f8a5` and static build `fdd287d`.
The recipe sets PAL client interface 995 and GPUOpen interface 42.
[PAL link list](https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1fb84f2d1c74415b042839f10/shared/amdgpu-windows-interop/pal/CMakeLists.txt)
[DVC pointers](https://github.com/ROCm/rocm-systems/tree/43fa692e568e65a1fb84f2d1c74415b042839f10/shared/amdgpu-windows-interop/pal/lib/Release/x64)
[AMD's revert](https://github.com/ROCm/rocm-systems/commit/54507c1e3e8c3ece61506d7a1572c31f3685581f)

- **PAL platform and services.** `pal.lib`, `palCompilerDeps.lib`, `palUtil.lib`, `addrlib.lib`,
  `vam.lib`, `DriverUtilsService.lib`, `SettingsRpcService2.lib` and `UberTraceService.lib`.
  The DLL carries PAL device and settings strings.
- **DevDriver.** `devdriver.lib`, `ddApi.lib`, `ddCommon.lib`, `ddCore.lib`,
  `ddEventClient.lib`, `ddEventParser.lib`, `ddEventServer.lib`, `ddEventStreamer.lib`,
  `ddNet.lib`, `ddRpcClient.lib`, `ddRpcServer.lib`, `ddRpcShared.lib`, `ddSocket.lib`,
  `ddYaml.lib`, `dd_common.lib`, `dd_crc32.lib` and `dd_settings.lib`. The DLL carries
  DevDriver type data.
- **Corroborated PAL dependencies.** `metrohash.lib`, `amdrdf.lib` and `zstd.lib`. The DLL
  has clusters of the pinned MetroHash64/128 constants, AMD RDF file markers and RDF stream
  type data. The public PAL RDF source uses zstd and the HIP DLL contains zstd frame-magic
  immediates. These observations support inclusion. The archive member list and exact RDF/zstd
  source revisions require upstream build records. The package includes the public PAL
  counterpart's notices.
- **Other PAL inputs.** `pal_lz4.lib`, `mpack.lib`, `cwpack.lib`, `dd_libyaml.lib`,
  `stb_sprintf.lib` and `pal_uuid.lib`. The link recipe identifies these archives.
  The selected object members, upstream versions and exact notice obligations remain open.
  Name-string searches cannot establish that a linker discarded an archive. Candidate texts
  include BSD-2-Clause for LZ4, MIT for MPack, CWPack and libyaml, and MIT or public-domain
  terms for stb_sprintf in the public counterparts. The exact UUID implementation is unverified.
- **Windows HSA and toolchain.** The open part of the link uses the pinned static HSA runtime,
  ROCT and the PAL loader's `amdhsaloader` → `amdhsacode` → `oclelf` chain. The HIP DLL uses
  the Windows static CRT (`/MT`). TheRock supplies header-only SIMDe 0.8.2 to the CLR build,
  whose MIT text is included as `simde.LICENSE`. Source selection and inlining affect which
  header code is emitted.
  [ROCclr PAL recipe](https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/clr/rocclr/cmake/ROCclrPAL.cmake)
  [ROCclr HSA recipe](https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/clr/rocclr/cmake/ROCclrHSA.cmake)

### MetroHash attribution

The complete pinned PAL MetroHash source tree has no upstream `NOTICE` file. Apache-2.0 §4(d)
requires passing through applicable attributions from a supplied NOTICE. The package carries
the Apache text and the pinned source's attribution to J. Andrew Rogers and AMD's modifications
in `metrohash.NOTICE`. Brilliance copies the vendor DLL unchanged. The corresponding archive's
own build metadata and any additional notices have not been established.
[Pinned MetroHash source](https://github.com/ROCm/rocm-systems/tree/43fa692e568e65a1fb84f2d1c74415b042839f10/shared/amdgpu-windows-interop/pal/shared/metrohash)

## Inside rocm_kpack.dll

| Component | Version or commit | Inside | Licence | Files here (upstream name) | Source |
|---|---|---|---|---|---|
| msgpack-cxx 7.0.0 (header-only) | cpp-7.0.0 | rocm_kpack.dll | BSL-1.0 | `msgpack-cxx.LICENSE` (`LICENSE_1_0.txt`) | https://github.com/msgpack/msgpack-c |
| rocm-kpack | `43fa692e568e65a1fb84f2d1c74415b042839f10` | rocm_kpack.dll | MIT | `rocm-kpack.LICENSE` (`LICENSE`) | https://github.com/ROCm/rocm-systems/tree/43fa692e568e65a1fb84f2d1c74415b042839f10/shared/kpack |
| zstd 1.5.7 (static, TheRock's bundled copy; dual BSD-3-Clause OR GPL-2.0-only, BSD option taken) | v1.5.7 | rocm_kpack.dll | BSD-3-Clause | `zstd.LICENSE` (`LICENSE`) | https://github.com/facebook/zstd |

## Inside amd_comgr.dll

TheRock builds COMGR from AMD's LLVM fork with `COMGR_STATIC_LLVM=ON`. The recipe selects LLVM
(including AMDGPU and SPIR-V), Clang, LLD, and AMD's SPIR-V translator. The DLL carries LLVM,
Clang and translator diagnostics, zlib 1.3.2's embedded copyright strings and zstd code markers.
The compiler recipe also builds AMD's device libraries, and this DLL contains named OCML/OCKL
resources and LLVM bitcode. Its VC++ CRT dependencies are shared. A final vendor link map
would settle the full inventory of object members and embedded compiler resources.
[TheRock compiler recipe](https://github.com/ROCm/TheRock/blob/9a27442c51d1857d642a0990bdd5de19a55226aa/compiler/CMakeLists.txt)
[TheRock compiler setup](https://github.com/ROCm/TheRock/blob/9a27442c51d1857d642a0990bdd5de19a55226aa/compiler/pre_hook_amd-llvm.cmake)
[COMGR link rules](https://github.com/ROCm/llvm-project/blob/bdc35841c97ff51400273b91d7bc05c96e19c2d9/amd/comgr/CMakeLists.txt)

| Component | Licence | Files here |
|---|---|---|
| COMGR 3.5.0, AMD LLVM commit `bdc35841c97ff51400273b91d7bc05c96e19c2d9` | Apache-2.0 WITH LLVM-exception and legacy NCSA | `amd_comgr.LICENSE.txt` (wheel's complete text) |
| LLVM, Clang and LLD, same commit | Apache-2.0 WITH LLVM-exception and legacy NCSA | `comgr-llvm.LICENSE`, `comgr-clang.LICENSE`, `comgr-lld.LICENSE` |
| LLVM Support, same commit | OpenBSD regex terms including BSD-3-Clause, xxHash BSD-2-Clause, MD5 public domain or permissive fallback, BLAKE3 CC0-1.0 or Apache-2.0 | `comgr-llvm-support.NOTICE`, `comgr-blake3.LICENSE` |
| SPIR-V LLVM Translator `24a9abfe0af17e3d2a0b37abfc3d21bf56a3ac2d` and its SPIR-V Headers `575b6512579ebde466ed3dfc04e413439d14d95d` | NCSA and MIT for headers used | `comgr-spirv-translator.LICENSE`, `comgr-spirv-headers.LICENSE`, `comgr-spirv-header.NOTICE` |
| AMD ROCm device libraries, same AMD LLVM commit | NCSA | `comgr-device-libs.LICENSE` |
| TheRock zlib 1.3.2 and zstd 1.5.7 | zlib and BSD-3-Clause | `zlib.LICENSE`, `zstd.LICENSE` |

The translator can optionally link SPIRV-Tools. A COMGR diagnostic identifies a separately
invoked SPIRV-Tools executable. SPIRV-Tools static membership remains unverified.

LLVM's regex implementation derives from Henry Spencer's regex and the OpenBSD adaptation.
The complete attribution and notices are in `comgr-llvm-support.NOTICE`.

## Inside the FFmpeg DLLs

Four components, each linked statically into the DLLs named. Which DLL holds each was read from
the DLLs' strings: zlib's `inflate 1.3.2` / `deflate 1.3.2`, dav1d's `libdav1d` and version,
libwebp's encoder, and the AMF interface.

| Component | Version or commit | Inside | Licence | Files here (upstream name) | Source |
|---|---|---|---|---|---|
| AMD AMF headers (headers only; the encoder is AMD's `amfrt64.dll` from the driver, loaded at run time, not shipped) | v1.5.2 (`AMF-headers-v1.5.2.tar.gz`) | avcodec-62.dll (`h264_amf`), avutil-60.dll (the AMF hwcontext) | MIT | `amf.LICENSE` (`LICENSE.txt`) | https://github.com/GPUOpen-LibrariesAndSDKs/AMF/releases/tag/v1.5.2 |
| dav1d | 1.5.3 | avcodec-62.dll | BSD-2-Clause | `dav1d.LICENSE` (`COPYING`); `dav1d.PATENTS` (`doc/PATENTS`) | https://code.videolan.org/videolan/dav1d (archive: https://github.com/videolan/dav1d/archive/1.5.3.tar.gz) |
| libwebp, with sharpyuv | 1.6.0 | avcodec-62.dll | BSD-3-Clause | `libwebp.LICENSE` (`COPYING`); `libwebp.PATENTS` (`PATENTS`) | https://chromium.googlesource.com/webm/libwebp (archive: https://github.com/webmproject/libwebp/archive/v1.6.0.tar.gz) |
| zlib | 1.3.2 | avcodec-62.dll, avformat-62.dll | Zlib | `zlib.LICENSE` (`LICENSE`) | https://github.com/madler/zlib (archive: https://github.com/madler/zlib/archive/v1.3.2.tar.gz) |

Notes on single rows:

- **Not inside: H.264 encoders.** `h264_amf` and `h264_mf` are FFmpeg's own LGPL wrapper code.
  They call encoders that are not in the package (see "H.264").
- **Patent texts.** `dav1d.PATENTS` is the Alliance for Open Media Patent License 1.0, which ends
  for a party that sues over the format. `libwebp.PATENTS` is Google's grant for WebP.
- **No GPL library is linked**, and no LGPL-3.0 one: FFmpeg is configured without
  `--enable-gpl`, `--enable-nonfree` and `--enable-version3`.
- Adding an FFmpeg library or encoder to `win\ffmpeg` requires indexing that component's licence.
  The package ships neither `avfilter` nor `avdevice`, and carries no FFmpeg command-line tools.

## Built into radiance.exe: AMD's ADL declarations

`win\os\gpu_win32.cpp` declares the few structures, constants and function types of AMD's ADL
(AMD Display Library) it needs to read each AMD card's board power, GFX activity and junction
temperature for the dashboard. They are taken from the ADL SDK's headers (`adl_sdk.h`,
`adl_defines.h`, `adl_structures.h`; GPUOpen-LibrariesAndSDKs/display-library commit
`84c881cb2136f04287eb3af12de00a9e2867aa9e`), which are MIT: `adl-sdk.LICENSE`, Copyright (c)
2016 - 2022 Advanced Micro Devices, Inc. The package ships no ADL code or DLL: the runtime,
`atiadlxx.dll`, comes with the AMD driver and is loaded at run time from System32. AMD's newer
ADLX is not used; its SDK licence does not allow an open-source engine to carry it.

## gguf-on-radiance

The Flash-Next Coder importer, architecture and opt-in GPU plugin come from
[zzpanic/gguf-on-radiance v0.1.4](https://github.com/zzpanic/gguf-on-radiance/tree/5c1c150f6d1cac50ea624f7ad30ebc045aac07ab).
See `gguf-on-radiance.LICENSE` (Apache-2.0), `gguf-on-radiance.NOTICE`,
`gguf-on-radiance.radiance.NOTICE`, `gguf-on-radiance.ggml.LICENSE` (MIT)
and `gguf-on-radiance.THIRD_PARTY.md` for copied and adapted code.

## RadianceTP4-Lab

`share\radiance-tp4lab\architectures\mistrallarge5.dll`, the experimental architecture plugin for the
NemoChonk Flash 422B IQ3R-S container, adapts Pearcenator's RadianceTP4-Lab
(https://github.com/Pearcenator/RadianceTP4-Lab, `main` at
`871d5a108c57b4567c498235166fddc50e244142`), Apache-2.0, on hazyumps's NemoChonk plugin. The fork is based
on Radiance v2.11.0: its `LICENSE` is the same text as the `LICENSE` one directory up, and its `NOTICE` is
Radiance v2.11.0's, byte for byte, with no notice of its own. `NOTICE`, one directory up, credits it.
The source tree also keeps the fork's `data/recipes/nemochonk-flash-iq3r-s.recipe` unchanged, under
`plugin/tp4lab`. The recipe is not in the package.

The core placement controls `place-shadow-slots` and `place-turnover-floor` adapt
the [planner and mover settings](https://github.com/Pearcenator/RadianceTP4-Lab/tree/f616a54bfd90550b3a5f205cbee4af0cbcc7a4f6)
from a later revision of the same project under Apache-2.0. See `NOTICE`.

## radiance-mesh

`share\radiance-mesh\architectures\mistrallarge5.dll` and `share\radiance-mesh\kernels\libr4d_mesh.dll`,
the second experimental plugin for NemoChonk Flash 422B, are ported from constantix's radiance-mesh
(https://github.com/constantix/radiance-mesh, branch `feat/ml5-pp2-r212` at
`5a03e2d0a1fb90f158ed6a696d2b247ab7fa2d9d`), Apache-2.0. The fork is based on Radiance v2.12.1. Its `LICENSE` is
the same text as the `LICENSE` one directory up. `NOTICE`, one directory up, credits it.

## NemoSand

The NemoSand component adapts RNA4219's M4-Sparse design from
https://github.com/RNA4219/NemoSand (v0.1.0). Its MITNC-1.0 notice and exclusion are in
`NemoSand.LICENSE`. Keep that notice and Section 2 with downstream copies and derivatives.
The generated architecture also uses the KTQ sources credited below. Weights are separate.
The combined model terms are available at /terms/licenses/nemosand.

## radiance-exl3, radiance-ktq and exllamav3

`NOTICE`, one directory up, names radiance-exl3 (Apache-2.0) and exllamav3 (MIT) for the EXL3-V3
kernels, which upstream Radiance maintains out of tree since 2.5; `radiance-exl3.NOTICE` keeps
radiance-exl3's notice and exllamav3's MIT text (Copyright (c) 2025 Turboderp,
https://github.com/turboderp-org/exllamav3).

Since 0.4.1 the package ships `ktqi` (`share\radiance\kernels\ktqi.dll`), the KTQ / EXL3-V3 trellis
kernels that serve keptn's Hy4-flash EXL3 files, built from keptn42's radiance-ktq
(https://codeberg.org/keptn42/radiance-ktq, mapped sources at tag `ktq-2.13.0-r0.7.7`, `9747abe5c3be30357ddd803d462affb33ec116ae`), Apache-2.0: `radiance-ktq.LICENSE`
and its notice `radiance-ktq.NOTICE` (Copyright 2026 keptn42 and the radiance contributors; its
routed-expert rows derive from radiance-exl3, Copyright 2026 Dylan Johnston; its decode is a
clean-room transcription of exllamav3's EXL3 format), with exllamav3's MIT text as
`radiance-ktq-exllamav3.LICENSE`. Since the `ktq-2.9.0` tags the notice also names ggml (llama.cpp,
MIT, Copyright (c) 2023-2026 The ggml authors) for keptn's `deepseek41_ktq` GGUF tables; Brilliance
does not build that plugin, but ships the notice whole with ggml's MIT text as
`radiance-ktq-ggml.LICENSE`.

Since 0.4.2 the package also ships `qwen4_ktq` (`share\radiance\architectures\qwen4_ktq.dll`), keptn's
Qwen4 KTQ architecture plugin from the same radiance-ktq tag, under the same licence and notice.
`bailing_ktq.dll` in the same directory comes from the same sources (`4d799bfd` plus `cc1ad866`). It serves the legacy Ling EXL3 containers made for
`bailing_exl3` at `exl3-2.4.1-r3.1` (`09d77fc18ff38d6928e073b4c6503e548e6fc92a`) under ABI 51.
Its Apache-2.0 licence and notices are in the same packaged files.

The optional OpenCast 6.5.0 kernel DLL and bundle tool come from Code000-211's
RadianceOpenCast (https://github.com/Code000-211/RadianceOpenCast, `main` at
`4e0b5bf08c81cb739bd2f2f41e8be98f5fac87e9`), Apache-2.0: `RadianceOpenCast.LICENSE` (Copyright 2026
RadianceOpenCast Contributors). The upstream has no separate notice; `NOTICE`, one directory up,
credits it.

## Attribution these licences ask for in the documentation

**ROCr (NCSA).** `amdhip64_7.dll` contains AMD's ROCr HSA runtime, redistributed under the
University of Illinois/NCSA Open Source License. Its notice, as `rocr-runtime.LICENSE` has it
(`rocr-hsa-runtime.LICENSE` is the same text dated 2014-2020):

    Copyright (c) 2014-2025, Advanced Micro Devices, Inc. All rights reserved.

    Developed by:

                    AMD Research and AMD HSA Software Development

                    Advanced Micro Devices, Inc.

                    www.amd.com

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to
    deal with the Software without restriction, including without limitation
    the rights to use, copy, modify, merge, publish, distribute, sublicense,
    and/or sell copies of the Software, and to permit persons to whom the
    Software is furnished to do so, subject to the following conditions:

     - Redistributions of source code must retain the above copyright notice,
       this list of conditions and the following disclaimers.
     - Redistributions in binary form must reproduce the above copyright
       notice, this list of conditions and the following disclaimers in
       the documentation and/or other materials provided with the distribution.
     - Neither the names of Advanced Micro Devices, Inc,
       nor the names of its contributors may be used to endorse or promote
       products derived from this Software without specific prior written
       permission.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
    THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
    OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
    ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
    DEALINGS WITH THE SOFTWARE.

**dav1d (BSD-2-Clause) and libwebp (BSD-3-Clause).** A binary redistribution reproduces the
copyright notice, the conditions and the disclaimer "in the documentation and/or other materials
provided with the distribution": `dav1d.LICENSE` and `libwebp.LICENSE`, beside this file, do
that.

Keep the MIT copyright and permission notices with substantial copies. Reproduce the NCSA and
BSD copyright notices, conditions and disclaimers in the distribution materials. Keep the
Apache-2.0 licence, applicable NOTICE attributions and any required modification notices.
The LLVM exception for portions embedded as a byproduct of compiling other software has
different scope from redistributing AMD's compiler DLL itself. Boost 1.0 exempts copies solely
in machine-executable object code from its text requirement. zlib requires preservation of
its source notice and attribution and marking conditions on the terms in its text. The package
includes those two texts as well.

## Where the source is

Brilliance links FFmpeg dynamically, through the five FFmpeg DLLs in `bin\`. Replacing all five
together with another build replaces FFmpeg, and every library inside them, in this program. The
replacement has to be ABI-compatible: the same DLL names (the same FFmpeg major versions), the
functions Brilliance imports, and the codecs it uses (the PNG, MJPEG, WebP, `h264_amf`, `h264_mf`
and AAC encoders, the MP4 muxer, and the decoders for the inputs you send).

**FFmpeg and the libraries inside its DLLs.**

- **FFmpeg's corresponding source** is the `n8.1.3` tag archive with the patches of vcpkg's
  `ffmpeg` port, applied by `win\ffmpeg\ports\ffmpeg\portfile.cmake` in the order it lists. The
  FFmpeg zip carries the whole recipe under `source\`, so the archive plus `source\ports\ffmpeg`
  is the complete source, and `source\build-ffmpeg.ps1` the scripts that build it.
  - **Archive:** https://github.com/ffmpeg/ffmpeg/archive/n8.1.3.tar.gz,
    SHA-256 `09f990289327d3ebfedf4fc15cae3f884a65dab7a5aac7bbb5b01ff83900efd9`,
    SHA-512 `8c667090bcdc70796caaa8cdc2cf82e57d7c7f6feedcb0ec7251cefd6a0c63b7cad203a86c800d3e2f69ca91255167aa4e631701060b96d576d1a9666ca7aafe`.
    The tag is also at https://git.ffmpeg.org/ffmpeg.git.
  - **FFmpeg is modified** by those patches. Each is vcpkg's, unedited:

    | Patch | Touches | What it does |
    |---|---|---|
    | 0002, 0004, 0007, 0024, 0046, 0047, 0049, 0050 | `configure` | MSVC linking, detection and UTF-8; library naming; dependency and pkg-config handling |
    | 0003 | `fftools/cmdutils.c` | a Windows include, for the programs |
    | 0005 | `libavcodec/x86/*.asm` | nasm compatibility |
    | 0013 | `libavcodec/mf_utils.c` | defines `WINVER` for the Media Foundation code |
    | 0040 | `libavformat/avformat.h`, `mux_utils.c` | adds `av_stream_get_first_dts`, an API for Chromium; the engine does not call it |
    | 0045 | `ffbuild/common.mak` | uses a prebuilt `bin2c` host tool |
    | 0048 | `configure`, `libavformat`, `libavcodec` cbs files | FFmpeg's upstream change 23039, backported |

  - **The configure switches** are vcpkg's per feature plus the "Brilliance" block in the same
    `portfile.cmake`. The full line is in the zip's `BUILDINFO.txt` and in each DLL
    (`avcodec_configuration()`). `ffmpeg.SOURCE` names the zip and its SHA-256.
- **The libraries' source** is the archive each row above names, at the version the vcpkg
  registry tag pins: each port's `portfile.cmake` in `microsoft/vcpkg` at commit
  `9e593bb18ea69cc5095e012465dcd675a822ed0d` holds its SHA-512. Their code is built unmodified.
  The ports' patches touch only build files:
  - zlib's `0001-no-version-script-on-ohos.patch`: `CMakeLists.txt`, for OpenHarmony;
  - libwebp's four: `CMakeLists.txt`, `cmake/cpu.cmake`, `cmake/WebPConfig.cmake.in`. They
    include CMake packaging, SDL and Android options, and MSVC SIMD flags.

  dav1d and the AMF headers have no patches. To use a modified version of one, change its port
  or source in the recipe, rebuild, and replace the DLLs in `bin\`.

**The ROCm Core SDK DLLs.** AMD built and published the binaries from the TheRock 10.2.0 release.
Brilliance applies no source or binary patches to these DLLs. The source and build recipe are
pinned as follows.

- TheRock, commit `9a27442c51d1857d642a0990bdd5de19a55226aa`:
  https://github.com/ROCm/TheRock/tree/9a27442c51d1857d642a0990bdd5de19a55226aa
- rocm-systems, commit `43fa692e568e65a1fb84f2d1c74415b042839f10`:
  https://github.com/ROCm/rocm-systems/tree/43fa692e568e65a1fb84f2d1c74415b042839f10
  (`projects/clr`, `projects/hip`, `projects/rocr-runtime`, `shared/kpack`,
  `shared/amdgpu-windows-interop`).
- AMD LLVM, commit `bdc35841c97ff51400273b91d7bc05c96e19c2d9`:
  https://github.com/ROCm/llvm-project/tree/bdc35841c97ff51400273b91d7bc05c96e19c2d9
  (`amd/comgr`, `llvm`, `clang`, `lld`, `amd/device-libs`). TheRock also pins the
  [AMD SPIR-V translator](https://github.com/ROCm/SPIRV-LLVM-Translator/tree/24a9abfe0af17e3d2a0b37abfc3d21bf56a3ac2d).
- msgpack-cxx `cpp-7.0.0` (https://github.com/msgpack/msgpack-c) and zstd `v1.5.7`
  (https://github.com/facebook/zstd) are TheRock's kpack inputs. TheRock builds zstd and zlib
  1.3.2 as static Windows dependencies. The vendor recipe keeps its Linux source-patching steps
  platform-specific. AMD's PAL MetroHash source carries AMD modifications. The precise delta
  between AMD's prebuilt PAL or wkmi archives and publicly available source is unresolved.

## AMD's Windows HIP distribution terms

**Terms present in the pinned build's sources.** The root of `shared/amdgpu-windows-interop`
carries the AMD Software End User License Agreement, included verbatim in
`amdgpu-windows-interop.EULA`. Sections 1 and 2 cover works incorporating the software and
provide a limited object-code grant for systems or components containing AMD products. Section
2.3 permits distribution of covered Derivative Works to partners and customers under terms at
least as restrictive, subject to any confidentiality agreement. Section 3 restricts distribution
of the Software outside the express grant and preserves upstream copyright, trademark and patent
notices. Section 4 gives applicable third-party terms priority for their own components.
[Pinned interop EULA](https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1fb84f2d1c74415b042839f10/shared/amdgpu-windows-interop/LICENSE)

**Terms for the complete wheel DLL.** AMD's public wheel carries a licence text for COMGR.
The wheel has no HIP DLL-specific licence or redistribution statement. The PAL subtree's MIT
text and the interop root's EULA are both present in the pinned sources. The available records
leave open which terms AMD applies to the full prebuilt PAL/DevDriver archive set and to
`wkmi.lib`, whether §2.3 covers re-bundling this unmodified vendor DLL in the public Brilliance
ZIP, and which downstream terms AMD requires. Carrying these texts documents their provenance
and preserves component notices.
[ROCm 10.2.0 component licensing](https://rocm.docs.amd.com/en/docs-10.2.0/about/license.html)
[AMD's description of the partial Windows build](https://github.com/ROCm/TheRock/blob/9a27442c51d1857d642a0990bdd5de19a55226aa/docs/development/windows_support.md#building-clr-from-partial-sources)

**Windows HIP SDK installer.** AMD's separate installer SDK agreement, Schedule A and §§2–4,
describes incorporation and object-code redistribution for covered materials, only for the AMD
hardware purpose and subject to an enforceable downstream EULA. Section 3 calls for substantially
similar terms to §§4, 5, 8, 10, 12, 15, 16 and 17, plus transfer and duplication limits, reverse
engineering limits, disclaimers and AMD liability limits, export obligations, restricted-purpose
notice and AMD's rights as a third-party beneficiary. AMD's Windows HIP SDK deployment
guidelines direct applications to use the driver-provided HIP runtime and describe application
distribution of HIP SDK libraries. No installer agreement or document reviewed identifies the
RC4 TheRock wheel's HIP DLL by version and hash as covered by an installer redistribution grant.
[AMD HIP SDK installer agreement](https://www.amd.com/content/dam/amd/en/documents/developer/hip-sdk-installer-license-agreement.pdf)
[AMD Windows HIP SDK deployment guidelines](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/conceptual/deployment-guidelines.html)

## Where each text was fetched

These texts were first fetched at the ROCm 10.1.0 pins and fetched again on 2026-12-02 at the
10.2.0 pins named above (rocm-systems `43fa692e56`, ROCm LLVM `bdc35841c`, SPIR-V LLVM Translator
`24a9abfe0a`), as the URLs say. Every text and every source file a notice is compiled from carries
the same licence terms at both pins; the upstream hashes below are unchanged, and the compiled
notices differ from their 10.1 versions only in the source links.

The SHA-256 column identifies the upstream bytes as fetched. Rows marked as compiled notices
give the hash of the file shipped. `llvm-openmp.LICENSE` and `msvc-runtime.NOTICE` come from
Visual Studio Build Tools.

| File | Fetched from | SHA-256 of the upstream file |
|---|---|---|
| `adl-sdk.LICENSE` | https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/display-library/84c881cb2136f04287eb3af12de00a9e2867aa9e/include/adl_sdk.h (whole header; the file here is its leading comment, with LF line ends) | `1d0141f0ff0d8ce11c40b1e37174827f6e0536620365b20d24b55f19adf97d63` |
| `amdgpu-windows-interop.EULA` | https://raw.githubusercontent.com/ROCm/rocm-systems/43fa692e568e65a1fb84f2d1c74415b042839f10/shared/amdgpu-windows-interop/LICENSE | `154bdf053ef72a3cbf01d0065cfcbc0188745de81b914f744f90a0bb8015d18a` |
| `amf.LICENSE` | https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/AMF/v1.5.2/LICENSE.txt (downloaded by vcpkg's `amd-amf` port) | `eb297397aaa455b5668ab67d216b83828466152dab123fa92384c6ec16b74170` |
| `dav1d.LICENSE` | `dav1d-1.5.3/COPYING` in `videolan-dav1d-1.5.3.tar.gz` (https://github.com/videolan/dav1d/archive/1.5.3.tar.gz, SHA-256 `cbe212b02faf8c6eed5b6d55ef8a6e363aaab83f15112e960701a9c3df813686`) | `dd92c3c2247c5651606fc23a5e2d6a1ebc5ace9a3e49cbde0e12f05ad1cb1ee5` |
| `dav1d.PATENTS` | `dav1d-1.5.3/doc/PATENTS` in the same archive | `335eca574598bf4ca181b12f708d6669e5a5e78c8e1513e5b35fa1f03901484b` |
| `elfio.NOTICE` | https://raw.githubusercontent.com/ROCm/rocm-systems/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/clr/rocclr/elf/elfio/elfio.hpp (whole header; the file here is its leading comment) | `e8f13ac81da4e93b9d44f4f9c1eb5ef6982396f59cf61d057b12386c91802eca` |
| `hip-clr.LICENSE` | https://raw.githubusercontent.com/ROCm/rocm-systems/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/clr/LICENSE.md | `b185aaa652b0bf066c37a0d6314ce4bf4521e4a3c9bf46edd2f6a777ac522223` |
| `hip.LICENSE` | https://raw.githubusercontent.com/ROCm/rocm-systems/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/hip/LICENSE.md | `b185aaa652b0bf066c37a0d6314ce4bf4521e4a3c9bf46edd2f6a777ac522223` |
| `libwebp.LICENSE` | `libwebp-1.6.0/COPYING` in `webmproject-libwebp-v1.6.0.tar.gz` (https://github.com/webmproject/libwebp/archive/v1.6.0.tar.gz, SHA-256 `93a852c2b3efafee3723efd4636de855b46f9fe1efddd607e1f42f60fc8f2136`) | `5aec868f669e384a22372a4e8a1a6cd7d44c64cd451f960ca69cc170d1e13acf` |
| `libwebp.PATENTS` | `libwebp-1.6.0/PATENTS` in the same archive | `cc3273e0694ea5896145e0677699b53471b03ea43021ddc50e7923fbb9f5023c` |
| `metrohash.LICENSE` | https://raw.githubusercontent.com/ROCm/rocm-systems/43fa692e568e65a1fb84f2d1c74415b042839f10/shared/amdgpu-windows-interop/pal/shared/metrohash/LICENSE | `1eb85fc97224598dad1852b5d6483bbcf0aa8608790dcc657a5a2a761ae9c8c6` |
| `msgpack-cxx.LICENSE` | https://raw.githubusercontent.com/msgpack/msgpack-c/cpp-7.0.0/LICENSE_1_0.txt | `c9bff75738922193e67fa726fa225535870d2aa1059f91452c411736284ad566` |
| `pal.LICENSE` | https://raw.githubusercontent.com/ROCm/rocm-systems/43fa692e568e65a1fb84f2d1c74415b042839f10/shared/amdgpu-windows-interop/pal/LICENSE | `0774a30583c3e28700537f2f3ca225128c271935baea7cbbed84a1a94a3c3f8b` |
| `rocclr.LICENSE` | https://raw.githubusercontent.com/ROCm/rocm-systems/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/clr/rocclr/LICENSE.md | `b185aaa652b0bf066c37a0d6314ce4bf4521e4a3c9bf46edd2f6a777ac522223` |
| `rocm-kpack.LICENSE` | https://raw.githubusercontent.com/ROCm/rocm-systems/43fa692e568e65a1fb84f2d1c74415b042839f10/shared/kpack/LICENSE | `e071e8c7d920817b6415f4b87c115c6aefafe137e36843b3723f28dde5f484c3` |
| `rocr-hsa-runtime.LICENSE` | https://raw.githubusercontent.com/ROCm/rocm-systems/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/rocr-runtime/runtime/hsa-runtime/LICENSE.md | `dac0a5360f50972cceaed16767bc9e94642aa497d558a74471e842f7192c7403` |
| `rocr-runtime.LICENSE` | https://raw.githubusercontent.com/ROCm/rocm-systems/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/rocr-runtime/LICENSE.txt | `ffa5a77ce21419e276bd9068faec94333128e49e1c95426d9c1d35435e8fe835` |
| `zlib.LICENSE` | `zlib-1.3.2/LICENSE` in `madler-zlib-v1.3.2.tar.gz` (https://github.com/madler/zlib/archive/v1.3.2.tar.gz, SHA-256 `b99a0b86c0ba9360ec7e78c4f1e43b1cbdf1e6936c8fa0f6835c0cd694a495a1`) | `e32ff4e00d9d94930537635291da39e7e612703334bf6fde8c7f1686fe8a45a2` |
| `zstd.LICENSE` | https://raw.githubusercontent.com/facebook/zstd/v1.5.7/LICENSE | `7055266497633c9025b777c78eb7235af13922117480ed5c674677adc381c9d8` |

### AMD SDK texts and source notices

| File | Source | SHA-256 |
|---|---|---|
| `amd_comgr.LICENSE.txt` | AMD's pinned wheel, `_rocm_sdk_core/share/doc/amd_comgr/LICENSE.txt`. Text matches [COMGR LICENSE.txt](https://github.com/ROCm/llvm-project/blob/bdc35841c97ff51400273b91d7bc05c96e19c2d9/amd/comgr/LICENSE.txt) after line-ending normalization. | `efa88a0f81075b46f0b5eed592d8c575a7014ba402b912da68926766464f9513` |
| `amd-hsa-loader.NOTICE` | Compiled NCSA source comments from [loaders.cpp](https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1fb84f2d1c74415b042839f10/shared/amdgpu-windows-interop/sc/HSAIL/ext/loader/loaders.cpp) and [executable.cpp](https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1fb84f2d1c74415b042839f10/shared/amdgpu-windows-interop/sc/HSAIL/ext/loader/executable.cpp), with the files carrying each text identified inside. | `9746c6f9d0125b24d09a23f8b8b5d80426ada426fe8818b22899d1df3eff6e26` |
| `comgr-blake3.LICENSE` | [LLVM BLAKE3 LICENSE](https://github.com/ROCm/llvm-project/blob/bdc35841c97ff51400273b91d7bc05c96e19c2d9/llvm/lib/Support/BLAKE3/LICENSE) | `6a94bedb8b707ed97f6e310d0d015ab14e0683ffa0a612b02958581b9cc9fc0e` |
| `comgr-clang.LICENSE` | [Clang LICENSE.TXT](https://github.com/ROCm/llvm-project/blob/bdc35841c97ff51400273b91d7bc05c96e19c2d9/clang/LICENSE.TXT) | `ebcd9bbf783a73d05c53ba4d586b8d5813dcdf3bbec50265860ccc885e606f47` |
| `comgr-device-libs.LICENSE` | [AMD Device Libraries LICENSE.TXT](https://github.com/ROCm/llvm-project/blob/bdc35841c97ff51400273b91d7bc05c96e19c2d9/amd/device-libs/LICENSE.TXT) | `a4e8e3ba6e9255928a29d3085f929de402e61413cb0c49276e16b558effa8a2a` |
| `comgr-lld.LICENSE` | [LLD LICENSE.TXT](https://github.com/ROCm/llvm-project/blob/bdc35841c97ff51400273b91d7bc05c96e19c2d9/lld/LICENSE.TXT) | `f7891568956e34643eb6a0db1462db30820d40d7266e2a78063f2fe233ece5a0` |
| `comgr-llvm-support.NOTICE` | Compiled notice with [COPYRIGHT.regex](https://github.com/ROCm/llvm-project/blob/bdc35841c97ff51400273b91d7bc05c96e19c2d9/llvm/lib/Support/COPYRIGHT.regex), [xxhash.cpp](https://github.com/ROCm/llvm-project/blob/bdc35841c97ff51400273b91d7bc05c96e19c2d9/llvm/lib/Support/xxhash.cpp), [xxhash.h](https://github.com/ROCm/llvm-project/blob/bdc35841c97ff51400273b91d7bc05c96e19c2d9/llvm/include/llvm/Support/xxhash.h) and [MD5.cpp](https://github.com/ROCm/llvm-project/blob/bdc35841c97ff51400273b91d7bc05c96e19c2d9/llvm/lib/Support/MD5.cpp). | `d4cd63b56302e025cba135f772c7215c8aa0fff28e7274a19ea3d67b6f4d6f1c` |
| `comgr-llvm.LICENSE` | [LLVM LICENSE.TXT](https://github.com/ROCm/llvm-project/blob/bdc35841c97ff51400273b91d7bc05c96e19c2d9/llvm/LICENSE.TXT) | `8d85c1057d742e597985c7d4e6320b015a9139385cff4cbae06ffc0ebe89afee` |
| `comgr-spirv-header.NOTICE` | Compiled notice with copyright and licence lines from [spirv.hpp](https://github.com/KhronosGroup/SPIRV-Headers/blob/575b6512579ebde466ed3dfc04e413439d14d95d/include/spirv/unified1/spirv.hpp) | `ed04b63a0421f95e60835ae733a96cc358f905ef00e232b9e56899db387d7040` |
| `comgr-spirv-headers.LICENSE` | [SPIR-V Headers LICENSE](https://github.com/KhronosGroup/SPIRV-Headers/blob/575b6512579ebde466ed3dfc04e413439d14d95d/LICENSE) | `ea43b1de38a6f90c488800d66dec1ed671e68cda530266bc96951fb5b6307613` |
| `comgr-spirv-translator.LICENSE` | [AMD SPIR-V LLVM Translator LICENSE.TXT](https://github.com/ROCm/SPIRV-LLVM-Translator/blob/24a9abfe0af17e3d2a0b37abfc3d21bf56a3ac2d/LICENSE.TXT) | `e3bc36440fc927c62d5cc24efeefe225a14d4e34ffeb0c92e430625cce9ee444` |
| `interop-libelf.NOTICE` | Compiled notices from [libelf and bundled headers](https://github.com/ROCm/rocm-systems/tree/43fa692e568e65a1fb84f2d1c74415b042839f10/shared/amdgpu-windows-interop/hsail-compiler/lib/loaders/elf/utils), with source paths inside. | `3e388fe81d79cf34a06f2bba3aa745098bb3bc124120ec6876e03d2346732cf7` |
| `metrohash.NOTICE` | Compiled source attributions as carried in [MetroHash64](https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1fb84f2d1c74415b042839f10/shared/amdgpu-windows-interop/pal/shared/metrohash/src/metrohash64.cpp) and [MetroHash128](https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1fb84f2d1c74415b042839f10/shared/amdgpu-windows-interop/pal/shared/metrohash/src/metrohash128.cpp). | `21d3849dcbda80562d40c082332e3ad0e8e9b1af3b04bede8f201d57c84356bc` |
| `pal-rdf.NOTICE` | Compiled notice with the MIT block from [amdrdf.cpp](https://github.com/GPUOpen-Drivers/pal/blob/c5e800072a32f68b6ccc4422936d96167c6e0728/src/core/imported/rdf/rdf/src/amdrdf.cpp), the public PAL counterpart. | `c4b5d53382396a2c7077048c873a8facf3f0e157d5d0c77b3ea7160d707e702e` |
| `pal-zstd.LICENSE` | [Public PAL RDF's zstd LICENSE](https://github.com/GPUOpen-Drivers/pal/blob/c5e800072a32f68b6ccc4422936d96167c6e0728/src/core/imported/rdf/imported/zstd/LICENSE) | `8b7bc50ec3ecee27224e17d4d316a939fa2ddda9c88e0ddc2f059ce432edbfb9` |
| `roct-thunk.LICENSE` | [ROCT Thunk Interface LICENSE.md](https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/rocr-runtime/libhsakmt/LICENSE.md) | `f45a5bc0bc68dd9a00e9609097788b1cbda79726fee02549cb0c04b90190b419` |
| `simde.LICENSE` | [SIMDe v0.8.2 COPYING](https://github.com/simd-everywhere/simde/blob/v0.8.2/COPYING) | `75ce0a8c5a7bff42fbd6f8f3b469b518132132c4f4948fb8d02b1ccb5d0df9d8` |
| `wkmi-header.NOTICE` | Compiled notice with the MIT SPDX comment from [wkmi.h](https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1fb84f2d1c74415b042839f10/shared/amdgpu-windows-interop/wkmi/wkmi.h). | `4355866a72e1c0dcfea8a9652f8966457cd1f95bfc6635254af978e06bc0f2c7` |
