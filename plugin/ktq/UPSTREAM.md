# radiance-ktq

## NemoChonk KTQ text intake, 2026-12-18

[keptn42/radiance-ktq PR 365](https://codeberg.org/keptn42/radiance-ktq/pulls/365),
merged at `5e9f3430a0cb431c32b8646b47e8867f69622645`, Apache-2.0.
`61a83bb3` provides the ungated expert clamp in the common bank, ABI,
host and GPU implementations and tests. The local SDK supplies the BF16
rounding field directly. `171ad958` supplies `plugins/nemochonk_ktq/`.
The Windows adaptation omits the vision tower and image injection and
leaves chaining at the runtime default. Its two claims are restricted to
`mistrallarge5` with `ktq` or `exl3`. Its kernels include the native
[GDP and sparse attention plugin](../nemochonk/UPSTREAM.md).
`tests/nemochonk_ktq_test.cpp` checks the mixed graph on both TP2 ranks.
The H385 presets use BF16 KV with optional two-token MTP.

## Earlier Windows intake, 2026-12-16

Base revision `4d799bfd664137472dbf1f9fe6a98b84ebe12369` updates the mapped common headers, host codec, KTQI, Bailing and Qwen4 KTQ. The host embedding gather uses the packed-table codec.

Reviewed through `447f04887b4983348eb8184894594e4db8dc45cc`. Applied `cc1ad86607e3564ab6ffc358a7bbe6fb36e672a5` to the mapped common, Bailing and Qwen4 sources and tests. These architectures can now select stock int8 records per tensor alongside KTQ records. The optional float32 residual path requires a separate `libr4d_qwen4moe` plugin outside the Windows package. PP2×TP2 and other unmapped plugin families remain separate.

The current Windows SDK uses epoch 2 and Radiance ABI 51.

## Prior port notes

The source pin below describes upstream, not DLL compatibility. Rebuild Windows plugins with
the matching [Brilliance SDK ABI 2](../../win/PLUGINS.md) on Radiance ABI 51.

- Upstream: keptn42/radiance-ktq (formerly radiance-exl3-oot), https://codeberg.org/keptn42/radiance-ktq
  (Apache-2.0; exllamav3's trellis decode is MIT).
- Base: `main` at 163ff57d0d677fc889b97dfb99e4397939b945a8 (2026-12-13, Radiance v2.9.0, plugin ABI 50,
  unreleased), taken 2026-12-13: 11 commits past tag ktq-2.9.0-r0.6.10 (88e744bb18c0c86fde17f93665071b08603797f6),
  merged 2026-12-12. Before that: ktq-2.6.0-r0.6.1, 53da394ab78cd1ae3ab0383e3a45cbe5e4981b77 (ABI 48).
- What main brought into the paths below (`git diff ktq-2.9.0-r0.6.10 163ff57d -- plugins common`), both files
  taken as upstream's bytes (ours were still r0.6.10's):
  - `2483459` refactor(common,gemma4,ktqquant): `MoeQKTQ::Cfg::sh_first_rows` (default 100, <= 0 turns
    sh_first off) replaces the fixed `kSharedFirstRows` in `pass`; `MoeQKTQ::Work::aq_in` / `aq_in_plane`, a
    caller's KtqAq site on `w.h.x` for the KTQ shared gate_up; `issue_ktq_proj_rows`' optional `out_r0`
    (`common/ktq_arch/rad_block_moe_q_ktq.h`, `common/ktq_arch/ktq_dense_op.h`). Its gemma4_ktq and ktqquant
    parts are in plugins this folder does not take.
  - `9df9c76` fix(common): the shared gate_up uses `w.aq_in` only when `wt_sh_gu.is_ktqi`.
  - In Brilliance's shipped plugins nothing sets `aq_in` or `sh_first_rows`, so qwen4_ktq and bailing_ktq run as
    before (the default 100 is the old constant).
  - Main's other commits touch nothing taken here: `model-catalog.json`, README, CONTRIBUTING, `tools/`, and
    `plugins/ricursive_ktq/README.md`. LICENSE, NOTICE and LICENSES are unchanged.
- Newest upstream release seen (2026-12-13): ktq-2.9.0-r0.6.10, 88e744bb. `main` 163ff57d is the base.
- Update steps: win/PLUGINS.md section 7.

File map. This folder mirrors keptn's tree one to one (since 0.4.6; before it, plugin/ktqi held it with flattened
names). Upstream path -> path here:

  plugins/ktqi/                  -> plugins/ktqi/
  common/ktqimport/              -> common/ktqimport/
  common/ktq_arch/ktqi_moe_bank.h -> common/ktq_arch/ktqi_moe_bank.h
  (added in 0.4.2, the same tag:)
  plugins/qwen4_ktq/             -> plugins/qwen4_ktq/
  common/ktq_arch/*.h (the rest)  -> common/ktq_arch/
  common/tests/                  -> common/tests/
  (added in 0.4.2 for Ling, the same tag:)
  plugins/bailing_ktq/           -> plugins/bailing_ktq/
  bailing_ktq is the successor (ABI 48, now 50) to bailing_exl3 at exl3-2.4.1-r3.1,
  09d77fc18ff38d6928e073b4c6503e548e6fc92a. It retains the (bailinghybrid, exl3) claim.
  (new in ktq-2.9.0, the same tag:)
  plugins/qwen4_ktq/rad_qsa.h, rad_block_ple.h -> the same (keptn's copies of stock arch/qwen4exp_fp8
    headers, modified for KTQ; found before Brilliance's stock copies through quote includes)
  common/ktq_arch/rad_pipe_relay.h, common/tests/pipe_relay_test.cpp -> the same (keptn's PP2xTP2 relay)
Not taken: plugins/libr4d_qwen4moe (deferred: an LLP64 pass of about 700 `long` sites, a peer-IPC HC
  junction with no Windows path, and gains that are mostly chained launches), plugins/libr4d_qwen4_prefill,
  plugins/libr4d_bailing, common/r4d_chain.h (only those delta libraries include it), and keptn's other
  architecture plugins (qwen35_ktq, gemma4_ktq, hyv4flash_ktq, deepseek41_ktq, nemotronh_ktq,
  nemotron35_embed_ktq, ricursive_ktq, ktqquant). Adding any of them is new scope.
Also taken unchanged: LICENSE, NOTICE, LICENSES/MIT-exllamav3.txt, LICENSES/MIT-ggml.txt (NOTICE's ggml
  section, for deepseek41_ktq, which is not built; kept so NOTICE stays upstream's bytes).
keptn's PP2xTP2 relay is off on Windows: the relay is POSIX (flock and mmap of /dev/shm), so
  CMakeLists.txt forces KTQ_ENABLE_PP2XTP2=OFF there and a RADIANCE_PIPE_STAGE request to qwen4_ktq or
  bailing_ktq is refused with RAD_E_UNSUPPORTED ("PP2xTP2 support is disabled in this build").
  pipe_relay_test is built only where the relay is on. Brilliance's own PP2xTP2 (plugin/pp2xtp2,
  hugypufy's arch/common/rad_pipe_relay.h) is separate and unaffected; keptn's header of the same name
  is not installed into the SDK (arch/CMakeLists.txt installs the KTQ headers flat in arch/).
Brilliance's own: CMakeLists.txt (stands in for keptn's root CMakeLists.txt), this file.
Outside this folder, Brilliance's tree reads common/ktqimport/include and common/ktq_arch from
  arch/CMakeLists.txt, tests/CMakeLists.txt and arch/common/rad_block_moe_q.h (the KTQ expert bank).
Brilliance changes to the vendored files are listed below, one line each.
  common/ktq_arch/rad_pipe_relay.h: the POSIX includes, PipeRelay::open's shm body and close's munmap behind
    !_WIN32; on Windows open refuses with RAD_E_UNSUPPORTED (with the relay off it is never reached).
  plugins/bailing_ktq/tests/bailing_ktq_test.cpp: cover a TP2 serial history pass with 41 rows and a 16-row
    logits limit (the max_tok bound it checks is upstream's own since ktq-2.9.0).
  plugins/ktqi/tests/ktqi_twopass_host_test.c: amalloc over _aligned_malloc on Windows (the UCRT has no
    posix_memalign), every later free mapped to _aligned_free; as Brilliance's exl3i copy did. Its KFD-guard
    fixture (new in ktq-2.9.0) makes directories with _mkdir on Windows (the UCRT mkdir takes no mode).
  plugins/ktqi/tests/test_twopass.hip, ktqi_gpu_test.hip: a RAD_* ternary inside a Run{} initialiser cast to
    uint32_t (enums are int on Windows; clang refuses the narrowing).
  common/tests/rad_test.h: cpu_seconds from GetProcessTimes on Windows (the UCRT has no clock_gettime),
    declared as tests/rad_test.h declares it.
  CMakeLists.txt (Brilliance's): ktq_arch_common (with Threads and KTQ_ENABLE_PP2XTP2, OFF on Windows),
    ktq_test_headers, ktq_add_claim_test and pipe_relay_test, as keptn's root CMakeLists.txt and
    cmake/KtqOotHelpers.cmake define them; the arch layer is defined before plugins/ktqi, whose
    ktqi_moe_cohort_arch_test needs it; the claim test is skipped on Windows (it needs an executable's
    exported symbols seen by a loaded module). On Windows ktqi links with /opt:nolldtailmerge and /Brepro,
    so its bytes depend on its source alone (the build id's string no longer moves .rdata; no link time
    stamp); keptn's plugins/ktqi/CMakeLists.txt is unchanged.
Dropped at ktq-2.9.0-r0.6.10, now upstream's own: the bailing_ktq history gather bound by max_tok; the
  qwen4_ktq quote includes of rad_qsa.h / rad_block_ple.h (and the CMake include path to
  arch/qwen4exp_fp8 that served them: upstream vendors both headers now); rad_qsa_ktq.h's second
  qsa_work_bkey_tail and its `block_size` parameter (upstream leaves the fusion to the vendored
  QsaIndexer, whose schema has no `block_size`), with qwen4_ktq_test's matching undeclared marker; and
  rad_block_moe_q_ktq.h's calib_dir() argument.
