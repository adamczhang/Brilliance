# radiance-ktq

## ktq-2.11.0-r0.7.0, 2026-12-19

[keptn42/radiance-ktq](https://codeberg.org/keptn42/radiance-ktq/src/tag/ktq-2.11.0-r0.7.0) at tag
`ktq-2.11.0-r0.7.0`, `a7f42cac01122ecdc39cef61fc2a0ba794b57cc0` (Radiance v2.11.0, ABI 52), Apache-2.0.
Every part of this folder is on this tag (KTQ moves as one unit, 2026-12-19). It was first
taken for keptn's Muse Glimmer 1.5 KTQ-v1 containers (`keptn/muse-glimmer-1.5-30b-ktq`): its TP2
file needs r0.7.0's host-mailbox all-reduce twins in `libr4d_museglimmer` when `p2p` is off, as it
always is on Windows. NemoChonk and `libr4d_bailing` followed the same evening. A three-way merge of
`789b9854..a7f42cac` over the paths below:

- `plugins/ktqi`, `plugins/bailing_ktq`, `common/ktq_arch`, `common/ktqimport`, `common/tests`,
  LICENSE and NOTICE: r0.7.0 (MoE prefill host seqlock, t-outer loads and BM=128 down; the
  optional `post_eps` of the dual-epsilon sandwich norm). Brilliance's Windows test edits below
  merged cleanly.
- `plugins/qwen4_ktq`: r0.7.0, whose 4c6322e parts (flat MTP norm, `mtp-draft-head-q2`) replace the
  hand port of the 2.11 alignment below. The optional f32 residual stream stays out, as before: it
  needs `libr4d_qwen4moe`, which is not built here. `rad_block_hc_f32.h` is not taken; the
  `f32-residual` option, its declare-time checks, its MTP gather and its host test are removed, and
  the FFN-to-next junction fuses only when no checkpoint cut falls in the batch (upstream's
  `allow_ckpt_fuse` is f32-only). The claim test expects two options again.
- keptn's PP2xTP2 relay left his main (`0f82a83`, archived to his `exp/pp2xtp2` branch). Its header
  `common/ktq_arch/rad_pipe_relay.h`, `common/tests/pipe_relay_test.cpp`, the
  `KTQ_ENABLE_PP2XTP2` switch and the Windows refusal that went with it are gone here too.
  [PP2xTP2](../pp2xtp2/UPSTREAM.md) is its own folder and is not affected.
- New: `plugins/museglimmer_ktq` (claims `museglimmer` at quant `ktq`; Muse Glimmer 1.0 and 1.5
  dense, vision and video, DFlash2), `plugins/libr4d_museglimmer` (gfx12 delta kernels: QK
  norm/RoPE/KV write, the sigmoid gate, sandwich norms, and the TP2 all-reduce sandwich in a P2P
  form and a host-mailbox `_host` form) and `common/r4d_chain.h`, which `libr4d_museglimmer`'s
  chained kernels include (Brilliance's engine supports chained launches).
- NemoChonk (all of `plugin/ktq` on one tag): a three-way
  merge of `plugins/nemochonk_ktq` from `789b9854`, taking upstream's logic (Rounds 5 and 6, the
  Radiance 2.11 prefill and decode fusions of `ee0f2b7`, per-linear `g8` for `gdp_out`, the fused
  all-reduce write and read, the sharded `fc2`, the MTP draft-vocab rerank guard), and
  `plugins/libr4d_nemochonk` as upstream's files (28 schemas, plus `mtp_couple_propose` below; 65 kernels: 50 plus the 15 host-mailbox
  `_host` twins of `eddb980`, which Windows' p2p-off TP2 uses), with `2efae58`'s shared headers in
  `common/r4d`. Upstream's `tests/nemochonk_ktq_test.cpp` and `tests/nemochonk_ktq_claim_test.cpp` come
  with it; Brilliance's own H385 test is now `tests/nemochonk_ktq_h385_test.cpp`.
- `plugins/libr4d_bailing` (a speed-up library for Ling's KTQ files): one chained op,
  `router_sigmoid_group_topk_scatter`, which `common/ktq_arch/rad_block_moe_q_ktq.h` already declares as
  an optional fusion for Ling's grouped sigmoid router.
- Not taken: `plugins/libr4d_qwen4moe` and `plugins/libr4d_qwen4_prefill`. Not taken: serves only an
  experimental profile (2026-12-19). Both speed up only the experimental Qwen4 KTQ m464
  profile, which runs without them.

Brilliance changes to the new plugins, one line each:
  plugins/libr4d_museglimmer/r4d_muse_ar_sandwich.hip, r4d_ar_seq.h: every `long` that is not `long long`
    is `int64_t`. The sandwich keeps device and pinned host pointers in those fields, and `long` is 32
    bits on Windows (LLP64).
  plugins/libr4d_museglimmer/r4d_rows.cpp: `r4d_museglimmer_check_kfd_topology` allows the load on
    Windows, which has no KFD sysfs (`dirent.h` only off Windows); the loader's gfx12 target check stands.
  plugins/libr4d_museglimmer/tests/libr4d_museglimmer_claim_test.cpp, libr4d_museglimmer_gpu_test.hip:
    LoadLibraryA and GetProcAddress in place of dlopen and dlsym on Windows, as libr4d_nemochonk's
    Windows tests do; the claim test's KFD fixture (mkdtemp under /tmp) becomes two calls that must
    allow the load. The GPU test skips its one-GPU 2-rank loopback test on Windows, which covers the
    all-reduce pair and its host twins (4 of 8 kernels): it needs both ranks resident at once from two
    streams, and on the test machine it failed its rank parity check and aborted (2026-12-19; main's copy too).
  plugins/libr4d_museglimmer/CMakeLists.txt: the GPU test has `TIMEOUT 0` (upstream 180).
  plugins/nemochonk_ktq/nemochonk_ktq.cpp: text only (the Pixtral image rows and `rad_block_vision.h` are
    not taken; `step` refuses encoder and image rows); `blk.*` linears resolve through `nm.ckpt` and
    `rad_ml5_linear.h`'s `ml5_linear_base`, so containers that store `mtp.mtp.blk.*` names load; `probe`
    keeps `chain_pays = RAD_CHAIN_ALWAYS`.
  plugins/nemochonk_ktq/rad_block_ml5_mtp.h: upstream's, without the image rows. Brilliance's earlier
    Windows MTP refactor (one shortlist path, a LinearQ-owned eh quantizer) is dropped for upstream's.
  plugins/nemochonk_ktq/rad_block_wide_resid.h, rad_block_latent_moe_ktq.h: the P2P-only fused
    all-reduce ops (`ar_wres_write_readout_rmsnorm`, `ar_wres_write_read*_norm_had_quant_i8g`,
    `ar_moe_gather_rmsnorm_had_quant_i8g`) are declared optional, so a missing row skips the fusion and
    the normal reduction stands; `WideRead::declare_ops` splits the read declarations out.
  plugins/nemochonk_ktq/rad_block_gdp.h: `gdp_out` by its checkpoint name; the fused post-quant only for
    a rotated linear (`ml5_rotated`).
  plugins/nemochonk_ktq/rad_block_sdsa.h: the fused o_q epilogue (`mqa_attn_sparse` writing the
    attention output's rotated int8 codes for `wo`, new in r0.7.0) is off on Windows unless
    `RADIANCE_NEMO_SDSA_FUSED_OQ=1`. With it on, NemoChonk Nano KTQ H385 on two cards answered every
    prompt as if it were empty: with libr4d_nemochonk loaded or not, with bf16 or FP8 KV, and with any
    one of the other r0.7.0 NemoChonk fusion switches off. With only this switch off, the same build
    passed text, tools and the tool roundtrips (2026-12-19). The libr4d kernel is the stock one, which
    main's NemoChonk never ran this way. The Nano launch proof is the regression check. The ML5 linear
    names come from `rad_ml5_linear.h`.
  plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h: `RAD_ML5_RELU2_ROUND` stays defined before the ML5
    and KTQ MoE headers, as upstream has it. The latent norm takes the fused all-reduce
    (`ar_rmsnorm_had_quant_i8g`) only when that op resolves to a kernel on this rank: a declared
    schema alone does not mean the Windows TP2 transport serves it, and NormQuant fails the load on
    an op that resolves to none. Otherwise the plain all-reduce runs before the norm.
  plugins/nemochonk_ktq/rad_ml5_linear.h: Brilliance's own (the name and rotation helpers above).
  plugins/libr4d_nemochonk/*.hip, common/r4d/r4d_args.h, r4d_ar_seq.h: LLP64, every `long` that is not
    `long long` is `int64_t` (the all-reduce mailboxes hold pointers there).
  plugins/libr4d_nemochonk/r4d_rows.cpp: ABI 52 asserts; shared ops report the SDK's stock schema
    (`rad_op_schema_find`), which the loader compares by position; no KFD sysfs on Windows; rows with an
    `init` are not concurrent (the router's init is serialized). It also declares `mtp_couple_propose`,
    the op of r0.7.0's `nemo_mtp_couple_proposal_wave`, with the SDK's schema: upstream Radiance's libr4d
    declares it, Brilliance's only in spechub, which the NemoChonk KTQ profiles do not load, and the
    loader refuses a library with an op no loaded plugin declares (29 schemas).
  plugins/libr4d_nemochonk/r4d_router_sigmoid_fused.hip: errors return `RAD_E_DEVICE`; row offsets are
    `size_t`; expert-base, contiguity and `K > INT_MAX` checks. Upstream's `r4d_matrix_fits` bounds checks
    in the older gdp_post and wres kernels were Brilliance's and are not in r0.7.0's files.
  plugins/libr4d_nemochonk/CMakeLists.txt: gfx1200/1201 only, WIN32 and HIP required, the schema probe
    not built.
  plugins/libr4d_nemochonk/tests/*: LoadLibraryA in place of dlopen; the claim test's KFD cases allow the
    load; the concurrency expectation follows the init rule above, and it expects 29 schemas. The GPU
    test skips its three one-GPU 2-rank loopback tests (`mtp_ar_fused`, `r5_ar_fusions`,
    `ar_host_twins`) on Windows: they need both ranks' kernels resident at once from two streams, which
    Windows does not promise, and on the test machine the test held its card spinning (2026-12-19). The test keeps
    `TIMEOUT 0`, since a ctest timeout would end a GPU process by force.
  plugins/libr4d_nemochonk/LICENSE, NOTICE: Brilliance's copies of the folder's licence and notice, kept.
  common/r4d/r4d_common.h: `lds_barrier` only in device code for gfx12, `__syncthreads()` otherwise.
  common/r4d/r4d_emit.h: `__builtin_clear_padding` on the kernel argument block.
  plugins/libr4d_bailing/r4d_router_group_scatter.hip: LLP64 (strides and indices are `int64_t`).
  plugins/libr4d_bailing/r4d_rows.cpp: no KFD sysfs on Windows (`dirent.h` only off Windows).
  plugins/libr4d_bailing/tests/*: LoadLibraryA in the claim and GPU tests; the host test's non-gfx12 KFD
    case allows the load on Windows.
  plugins/libr4d_bailing/CMakeLists.txt: the schema probe module is not built on Windows; the GPU test has
    `TIMEOUT 0` (upstream 180).
  Every GPU test taken or touched here has `TIMEOUT 0`: a ctest timeout ends the process by force, and
  the project's rules forbid ending a GPU process that way (main's precedent, `libr4d_nemochonk`). ktqi's GPU
  tests still carry upstream's timeouts (180-900 s); they are left for a later pass.
The CMake files of the museglimmer plugins are upstream's, apart from libr4d_museglimmer's GPU-test timeout above. In Brilliance's CMakeLists.txt
libr4d_bailing follows libr4d_nemochonk, then the museglimmer plugins. `museglimmer_ktq_claim_test` is skipped on Windows like the other
`ktq_add_claim_test` targets. Brilliance's loader discovers `libr4d_museglimmer.dll` by itself: its ops
are its own names and shadow none of libr4d's.

Pending, to report upstream (not changed here):

- libr4d `r4d_attn_mqa_sparse_h256.hip` (stock Radiance 2.11.0): in the bf16-KV body, the unsplit
  epilogue's o_q branch (`store_output`) stages bf16 into `s_kv.out`, a member of the same LDS union as
  the V tile (`s_kv.vt`) that the last PV step has just read, with no barrier between the two. A fast
  wave can overwrite V that a slower wave is still loading. The FP8 body stages into `s_k`, apart from
  `s_vt`. Found while isolating the fused o_q fault above; not shown to be its cause, since a launch of up
  to 64 rows takes the split path when it gets the scratch its row's hook asks for.
- The fused o_q fault itself, once its cause is known.

## Radiance 2.11.0 alignment, 2026-12-19 (superseded by r0.7.0, NemoChonk included)

The base stays `789b9854a5588ec70377f3b4e61ce2389bdf1836`. Brilliance's
Radiance 2.11.0 merge (ABI 52) needed parts of keptn42's own 2.11 port,
[PR 387](https://codeberg.org/keptn42/radiance-ktq/pulls/387), merged into
KTQ `main` at `416f6d2`. Those commits do not apply cleanly to this base, so
the parts below were ported by hand, following them as closely as the base
allows:

- `520cd58`: stock 2.11 now declares `relu2_clamped_had_quant_i8g`,
  `relu2_clamped_quant_fp8` and `router_sigmoid_gemm_topk_scatter`. The
  loader compares schemas by position and would refuse the whole
  `libr4d_nemochonk` DLL on a mismatch.
  - `plugins/libr4d_nemochonk/r4d_rows.cpp`: both relu2 ops take stock's
    parameter order and operand names. The fp8 op gains stock's optional
    `active_rows`. The router op is `nemo_router_sigmoid_gemm_topk_scatter`.
    The asserts read ABI 52.
  - `plugins/libr4d_nemochonk/r4d_relu2_quant.hip`: the fp8 kernel declines
    a bound `active_rows`, which this base does not implement (520cd58's
    `live_idx` replacement is not here). Its `ue8m0` and `round` defaults
    are now stock's 0, because the row can also serve stock callers. KTQ's
    own callers pass both.
  - `plugins/libr4d_nemochonk/r4d_shapes.cpp`: describes the fifth operand.
  - `common/ktq_arch/rad_block_moe_q_ktq.h`: parameters in schema order.
    The router prefers the `nemo_` op and falls back to stock's only for a
    BF16 router weight.
  - The claim test expects ABI 52 and the renamed router.
- `4c6322e`, Qwen4 part:
  - `plugins/qwen4_ktq/rad_block_mtp_hc_ktq.h`: `ngroup = 1`, the flat MTP
    pre-fc norm, as stock 2.11.0 has it. `qwen4_ktq_test` expects 1.
  - The `mtp-draft-head-q2` option (`on`, `auto`, `off`) is in
    `qwen4_ktq_plugin.cpp` and `qwen4_ktq.cpp`. The claim test expects two
    options.
- `d875002` / `13dfb7a`: the standalone `find_package(radiance 52)` in the
  root and `libr4d_nemochonk` CMake files.

Pending from `main` `416f6d2` at the time (all in r0.7.0 and taken with it, except the plugins this folder
does not take):

- `bd798f6`, NemoChonk Round 6: DPP16 butterflies, single-pass
  `rmsnorm_had_quant_i8g`, `sdsa_dense_prep`, `verify_had_rows`,
  `dsp8_merge` and `proposal_wave`;
- 520cd58's `nemo_mqa_attn_sparse`, `nemo_gdp_update_rsplit`,
  `ar_wres_write` and `live_idx` parts, which target files this base does
  not carry;
- `2efae58`'s shared `common/r4d` header move;
- the `deepseek41_ktq` vision check, a plugin this folder does not take;
- `0f82a83`'s PP2xTP2 archive, which has no effect here because
  [PP2xTP2](../pp2xtp2/UPSTREAM.md) is its own folder.

The current Windows SDK uses epoch 2 and Radiance ABI 52.

## Windows refresh, 2026-12-18

[keptn42/radiance-ktq](https://codeberg.org/keptn42/radiance-ktq/src/commit/789b9854a5588ec70377f3b4e61ce2389bdf1836)
at `789b9854a5588ec70377f3b4e61ce2389bdf1836`, Apache-2.0, ABI 51.
The mapped common headers, KTQI, Bailing and Qwen4 include shared-SUH
prefill, fused int8 gates and the TP2 gather preference. The Windows Qwen4
build continues to omit the optional float residual path requiring
libr4d_qwen4moe. Windows allocation, tests, disabled relay and SDK exports
are retained. The upstream NOTICE and SPDX headers accompany the port.

`plugins/nemochonk_ktq` includes optional U2 MTP reranking, sharded FFNs
and tiered scoring. The separate `plugins/libr4d_nemochonk` DLL supplies
15 RDNA4 rows for nine operations, using the canonical Windows weight
and decay parameters. The two experimental KTQ profiles explicitly name
it. The Windows loader skips it during automatic discovery. The router
is serialized. Windows omits peer IPC, ar_wres_write, chaining and vision.
The normal reduction remains responsible for cross-rank sums.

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
`tests/nemochonk_ktq_h385_test.cpp` (renamed from `tests/nemochonk_ktq_test.cpp` at r0.7.0, whose own plugin test took that name) checks the mixed graph on both TP2 ranks.
The H385 presets use BF16 KV with optional two-token MTP.

## Earlier Windows intake, 2026-12-16

Base revision `4d799bfd664137472dbf1f9fe6a98b84ebe12369` updates the mapped common headers, host codec, KTQI, Bailing and Qwen4 KTQ. The host embedding gather uses the packed-table codec.

Reviewed through `447f04887b4983348eb8184894594e4db8dc45cc`. Applied `cc1ad86607e3564ab6ffc358a7bbe6fb36e672a5` to the mapped common, Bailing and Qwen4 sources and tests. These architectures can now select stock int8 records per tensor alongside KTQ records. The optional float32 residual path requires a separate `libr4d_qwen4moe` plugin outside the Windows package. PP2×TP2 and other unmapped plugin families remain separate.

The SDK at that intake used epoch 2 and Radiance ABI 51.

## Prior port notes

The source pin below describes upstream, not DLL compatibility. Rebuild Windows plugins with
the matching [Brilliance SDK ABI 2](../../win/PLUGINS.md) on Radiance ABI 52.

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
  (ktq-2.9.0's common/ktq_arch/rad_pipe_relay.h and common/tests/pipe_relay_test.cpp, keptn's PP2xTP2
  relay, left upstream at ktq-2.11.0-r0.7.0 and are gone here too.)
  (added at ktq-2.11.0-r0.7.0:)
  plugins/museglimmer_ktq/       -> plugins/museglimmer_ktq/
  plugins/libr4d_museglimmer/    -> plugins/libr4d_museglimmer/
  common/r4d_chain.h             -> common/r4d_chain.h
  plugins/nemochonk_ktq/         -> plugins/nemochonk_ktq/
  plugins/libr4d_nemochonk/      -> plugins/libr4d_nemochonk/
  plugins/libr4d_bailing/        -> plugins/libr4d_bailing/
  common/r4d/                    -> common/r4d/
Not taken: plugins/libr4d_qwen4moe and plugins/libr4d_qwen4_prefill (serve only an experimental profile,
  2026-12-19), plugins/libr4d_hy4flash, plugins/libr4d_ricursive, and keptn's other architecture
  plugins (qwen35_ktq, gemma4_ktq, hyv4flash_ktq, deepseek41_ktq, nemotronh_ktq, nemotron35_embed_ktq,
  nemotron35_decision_ktq, ricursive_ktq, ktquant). Adding any of them is new scope.
Also taken unchanged: LICENSE, NOTICE, LICENSES/MIT-exllamav3.txt, LICENSES/MIT-ggml.txt (NOTICE's ggml
  section, for deepseek41_ktq, which is not built; kept so NOTICE stays upstream's bytes).
Brilliance's own PP2xTP2 (plugin/pp2xtp2, hugypufy's arch/common/rad_pipe_relay.h) never used keptn's
  relay, and was not affected when it went.
Brilliance's own: CMakeLists.txt (stands in for keptn's root CMakeLists.txt), this file.
Outside this folder, Brilliance's tree reads common/ktqimport/include and common/ktq_arch from
  arch/CMakeLists.txt, tests/CMakeLists.txt and arch/common/rad_block_moe_q.h (the KTQ expert bank).
Brilliance changes to the vendored files are listed below, one line each.
  plugins/bailing_ktq/tests/bailing_ktq_test.cpp: cover a TP2 serial history pass with 41 rows and a 16-row
    logits limit (the max_tok bound it checks is upstream's own since ktq-2.9.0).
  plugins/ktqi/tests/ktqi_twopass_host_test.c: amalloc over _aligned_malloc on Windows (the UCRT has no
    posix_memalign), every later free mapped to _aligned_free; as Brilliance's exl3i copy did. Its KFD-guard
    fixture (new in ktq-2.9.0) makes directories with _mkdir on Windows (the UCRT mkdir takes no mode).
  plugins/ktqi/tests/test_twopass.hip, ktqi_gpu_test.hip: a RAD_* ternary inside a Run{} initialiser cast to
    uint32_t (enums are int on Windows; clang refuses the narrowing).
  common/tests/rad_test.h: cpu_seconds from GetProcessTimes on Windows (the UCRT has no clock_gettime),
    declared as tests/rad_test.h declares it.
  CMakeLists.txt (Brilliance's): ktq_arch_common (with Threads), ktq_test_headers and
    ktq_add_claim_test, as keptn's root CMakeLists.txt and
    cmake/KtqOotHelpers.cmake define them; the arch layer is defined before plugins/ktqi, whose
    ktqi_moe_cohort_arch_test needs it; the claim test is skipped on Windows (it needs an executable's
    exported symbols seen by a loaded module). On Windows ktqi links with /opt:nolldtailmerge and /Brepro,
    so its bytes depend on its source alone (the build id's string no longer moves .rdata; no link time
    stamp); keptn's plugins/ktqi/CMakeLists.txt is unchanged. It adds the two museglimmer plugins after
    libr4d_nemochonk.
  The libr4d_museglimmer and qwen4_ktq changes are listed under ktq-2.11.0-r0.7.0 at the top.
Dropped at ktq-2.9.0-r0.6.10, now upstream's own: the bailing_ktq history gather bound by max_tok; the
  qwen4_ktq quote includes of rad_qsa.h / rad_block_ple.h (and the CMake include path to
  arch/qwen4exp_fp8 that served them: upstream vendors both headers now); rad_qsa_ktq.h's second
  qsa_work_bkey_tail and its `block_size` parameter (upstream leaves the fusion to the vendored
  QsaIndexer, whose schema has no `block_size`), with qwen4_ktq_test's matching undeclared marker; and
  rad_block_moe_q_ktq.h's calib_dir() argument.
