# radiance-ktq

## ktq-2.12.0-r0.7.5 (partial: ktqi and common), 2026-12-23

For keptn's Muse Glimmer 1.5 KTQ v2.1 files (`keptn/muse-glimmer-1.5-30b-ktq` @ `8ebd29ad1e`, `*-dflash2.rad`:
selective a8g128 activations), which need radiance-ktq >= ktq-2.12.0-r0.7.5. The NemoChonk plugins are held at
r0.7.4 (below).
[keptn42/radiance-ktq](https://codeberg.org/keptn42/radiance-ktq/src/tag/ktq-2.12.0-r0.7.5) at tag
`ktq-2.12.0-r0.7.5`, `64d264c1e7be7f11cbf2df3244f3c3b7fb2b8340` (Radiance v2.12.0, ABI 52; radiance-target.json
unchanged). `e5c73362..64d264c1` over the file map: 27 upstream commits, 53 files in the map, none added or removed.
- Taken (ours equalled r0.7.4): 21 files under plugins/ktqi and common.
- Clean three-way merges: plugins/ktqi/tests/{ktqi_gpu_test.hip, ktqi_twopass_host_test.c, test_moe.hip,
  test_twopass.hip} (Brilliance's Windows lines kept).
- Resolved by hand: common/ktq_arch/rad_block_moe_q_ktq.h: upstream's unscoped/legacy glm_router stem lookup
  (#1589), with Brilliance's `glm_router_base` taking precedence when set.
- NOT taken: plugins/nemochonk_ktq and plugins/libr4d_nemochonk stay at r0.7.4 bytes. Upstream's r0.7.5 rework
  of both (TP8 collectives, MTP, GDP, row-sharded eh_proj; 27 files) conflicts with Brilliance's Windows deltas
  in 14 files and 44 hunks even after llp64_sweep, and Muse Glimmer does not use them. They share only
  common/r4d_chain.h and rad_block_moe_q_ktq.h with the changed set.
- museglimmer_ktq, libr4d_museglimmer, qwen4_ktq, bailing_ktq, libr4d_bailing: no upstream change in this range.
- LLP64: ktqi's new upstream code keeps upstream's bytes, as the r0.7.4 port does (its `long`s are host-side
  counters and sizes, not device addresses).
- radiance-target.json, NOTICE, LICENSE and the folder list: unchanged upstream; no new or removed files, so
  win/upstream/upstream-paths.tsv is unchanged.
Checked on GPU (2026-12-23, one R9700, a HIP build of this port with MSVC 14.52.37025, SDK 10.0.28000.0; the
release toolset is 14.51):
  Built: ktqi, museglimmer_ktq, libr4d_museglimmer, qwen4_ktq, bailing_ktq, libr4d_bailing, nemochonk_ktq,
    libr4d_nemochonk (the last two at r0.7.4 source against the new common).
  Tests: 28 of 29 KTQ tests pass on one card: ktqi test_aq, test_ks, test_moe, test_r16, test_rerank, test_twopass
    (2,219 checks), ktqi_gpu_test, embed_ktqi(_gpu)_test and the ktqi host/plan/arch tests; museglimmer_ktq_test,
    libr4d_museglimmer claim (14 schemas, 34 kernels) and GPU; libr4d_nemochonk claim (50 schemas, 280 kernels,
    289 IQ8R) and GPU; nemochonk_ktq_test, qwen4_ktq_test, bailing_ktq_test, libr4d_bailing claim and GPU.
    libr4d_bailing_host_test fails `kfd_topology_line_parser_handles_cpu_gfx12_and_non_gfx12` (cannot make its
    temporary directory on Windows); libr4d_bailing is unchanged in this range.
  Launches (one card, text only, 1 x 524,288 tokens, i8 KV): Muse Glimmer 1.5 v2.1 m555-dflash2 and the older
    m500-tp1 both load and pass chat, streaming, a tool round trip and thinking off; m555 recalls a needle in a
    358,475-token prompt. BetterBench (3 passes) against the stock r0.7.4 package serving m500: prefill
    1,997-2,135 tok/s against 1,344-1,406 (+49-52%), decode within noise.
  Not run: TP2/TP4 Muse Glimmer, NemoChonk, Qwen4 KTQ, Hy4-flash and Ling files (one card here).
  Not updated: REFERENCE.md's KTQ settings for r0.7.5.

## ktq-2.12.0-r0.7.4, 2026-12-21

[keptn42/radiance-ktq](https://codeberg.org/keptn42/radiance-ktq/src/tag/ktq-2.12.0-r0.7.4) at tag
`ktq-2.12.0-r0.7.4` (tag object `c89502d1`), `e5c733622c9eb50baf719bba44bae3d60b66697d` (Radiance v2.12.0,
ABI 52), Apache-2.0 (exllamav3's trellis code MIT). Every part of this folder is on this tag. Containers are
not re-converted and no profile changes. A three-way merge of `c4ce448c..e5c73362` over the paths in the file
map (68 upstream commits; 195 files changed, 89 of them in the map): 45 files taken as upstream's bytes (ours
equalled r0.7.2's), 7 new files, 21 clean merges and 16 resolved by hand, listed below. NOTICE, LICENSE and
the folder list are unchanged. Outside the map: `libr4d_hy4flash`, `libr4d_deepseek41`, `libr4d_ricursive`,
`libr4d_qwen4moe`, the other architecture plugins, tools, CI and docs.

Why r0.7.4 and not r0.7.3. r0.7.3 (`ef412f3a`, the same day) removed every legacy `("<arch>", "exl3")`
container claim and the `exl3i` tensor encoding (upstream PR #433). That would have refused keptn's Hy4-flash
EXL3 files (`hy4-2card*`, `hy4-4card-m410`) and the Ling Sante EXL3 files (`ling-sante-exl3-m300-*`), which
the shipped profiles load. r0.7.4 is r0.7.3 with that removal reverted (PR #447, `b6f76dd`, an exact reverse
of `27c6686` for every file in the map) and the cutover deferred to r0.8.0. `bailing_ktq`'s `exl3` claim and
ktqi's `exl3i` encodings are present here.

- `plugins/nemochonk_ktq`, `plugins/libr4d_nemochonk`: NemoChonk Flash 422B on four and eight cards
  (`r4d_ar_wres_nrank.hip`, `r4d_ar_wres_wht6_nrank.hip`: the TP4/TP8 all-reduces; `r4d_gdp_chunk_nemo.hip`;
  Ragged-KTQ-v1 dead-neuron compaction), the SDSA prefill LayerNorm shared-memory race fix (`lds_barrier`,
  issues #418 and #419), IQ8R and preload `kpar2` GEMM forms, sparse MQA `H=32 BQ=1`, GDP `fused22` value
  splits, the wide-residual block with optional declarations and stock fallbacks, and two defaults turned on:
  `RADIANCE_NEMO_PREFILL_OVERLAP` (the lane-1 prefill overlap, with the `#1453` router row-split guard,
  `MoeQKTQ::Config::no_router_row_split`) and `RADIANCE_NEMO_SHARD_DSA`.
- `plugins/libr4d_museglimmer`, `plugins/museglimmer_ktq`: TP4 all-reduce sandwich rows (with `_host` twins),
  chained BF16 `logit_rerank`, mixed-BF16 attention, GQA 8 WMMA, split `gqa=16` window rows.
- `plugins/bailing_ktq`, `plugins/libr4d_bailing`: the fused grouped sigmoid router GEMM plus top-k scatter
  (new `r4d_router_group_gemm_scatter.hip`, M up to 64) with a three-tier fallback in `rad_block_moe_q_ktq.h`.
- `plugins/ktqi`, `common/ktqimport`: the Ragged-KTQ-v1 blob ABI (new `ktqi_ragged_abi.h`), ragged decode and
  prefill tiles, `KTQI_MOE_H_A8` prefill-only, zeroed `KtqiMoe` padding (the co-resident unload replay fix, #438).
- All libraries: `RADIANCE_CHAIN_UNBOUNDED=1` by default, as Radiance 2.12.0 lifts the 384-wave chain cap.

Windows notes for r0.7.4:
  Host twins: every collective row with a write or n-rank init and one P2P constraint gets a `_host` twin
    (`host_twins()` in `libr4d_nemochonk/r4d_rows.cpp`): 93 collective rows, 93 twins (was 23 of 23), 280
    kernels in all. The n-rank twins' host init uses `hipHostMalloc` (coherent, mapped, portable) as the
    two-rank twins do. libr4d_museglimmer's new four-rank rows have their own `_host` twins.
  Concurrency: upstream marks a collective concurrent only in its lane-1 overlap form (`overlap=1`, its own
    mailbox instance); Brilliance keeps every other row with an init serialized, as before.
  Defaults: `RADIANCE_NEMO_PREFILL_OVERLAP` follows upstream (on). It engages only on two or more cards with
    prompts over 64 tokens, on the engine's second lane (a stream and events on the HIP backend).
    `RADIANCE_CHAIN_UNBOUNDED` follows upstream; Windows never chains (only the AQL backend does), so it sizes
    plain launches only. `RADIANCE_NEMO_SHARD_DSA` follows upstream but has no effect on Windows: the SDSA
    row-sharded prefill needs the fused o_q epilogue, which stays off there (`RADIANCE_NEMO_SDSA_FUSED_OQ`).
  Fusions: upstream now enables the wide-residual write path whenever a fused all-reduce + write + read row
    is declared, not only `ar_wres_write`, so on Windows the TP2 packed all-reduce + write + MoE gather +
    latent norm runs through its `_host` twin in place of the latent `ar_rmsnorm`. The GDP update's fused
    o_norm + i8g form (`nemo_gdp_update_rsplit` with `norm_eps`) replaces `gdp_post`, and the up GEMM's
    ReLU^2 epilogue also covers group 256 for up to 8 rows.
  Checked on GPU (2026-12-21, R9700, -20% / -20 mV / 2518 MHz, a HIP build of this port):
    Device tests on one card: libr4d_museglimmer, libr4d_nemochonk, libr4d_bailing, ktqi `test_moe` and
      `ktqi_gpu_test` pass. The loopbacks that put several ranks on one card are skipped on Windows, so the
      four- and eight-rank all-reduces are built and claimed but have not run on cards.
    Selection tables (`--debug-graph`, two cards, p2p off): NemoChonk Nano resolves 7 collective rows (10 with
      MTP, 18 with MTP and `tp-wire: wht6`) and Muse Glimmer h650 2, all to `_host` twins; no collective of
      these libraries resolves to a P2P row. Ling Sante and Hy4-flash resolve their ktqi rows.
    Launches, each loading, answering and stopping cleanly: NemoChonk Nano h385 TP2 with and without MTP (an
      807-token prompt, prefill overlap on by default), Muse Glimmer 1.5 m500 (one card) and h650 (TP2) with the
      release kit's text, tools, thinking, picture and video checks and DFlash2 drafting, Qwen4-35B m464 (one
      card), Hy4-flash EXL3 m300 TP2 and m410 TP4 `-b32`, Ling Sante EXL3 m300 TP2 and TP4 `-b32`, and
      Flash-Next TP2 with libr4d_nemochonk in its kernel list. TP2 is buses 3 and 9.
    Peak VRAM a card, in GiB: Glimmer m500 31.05, h650 30.98; NemoChonk Nano 23.45 (24.37 with MTP); Qwen4 30.39;
      Hy4 TP2 31.05; Ling TP2 28.86; Flash-Next 30.97; on bus 32, Hy4 TP4 30.88 and Ling TP4 18.72.
    Not run: Muse Glimmer h700 (its file is archived), NemoSand, and NemoChonk Flash 422B (no file here).

Brilliance changes made at this merge, one line each (the r0.7.2, r0.7.1 and r0.7.0 lists below still hold):
  LLP64: the new `r4d_ar_wres_nrank.hip`, `r4d_ar_wres_wht6_nrank.hip`, `r4d_gdp_chunk_nemo.hip` and
    `r4d_flash_nrank_decl.h`, and upstream's new code in `r4d_muse_tail.hip`, `r4d_gdp_update_rsplit.hip` and
    `r4d_dsa_score_prefill.hip`, have their lone `long` made `int64_t`; the first five gain the `Modified for
    Brilliance on Windows (LLP64)` line. The clean merges kept their existing ones.
  plugins/libr4d_nemochonk/CMakeLists.txt: Brilliance's, with the three new sources.
  plugins/ktqi/CMakeLists.txt (added after the merge, 2026-12-21): `KTQI_BUILD_ID` is a definition of `rows.c`
    for the `ktqi` target only, not of the whole target. The id is `git describe`, so upstream's rule compiled
    all of ktqi again after every commit, about eight minutes for two chips with no KTQ change. `rows.c` is the
    only file that reads it, and `rad_plugin_info` reports the same text. `KTQI_BUILD_TARGET` stays on the
    target: it changes only with the GPU target list.
    At the next tag: take upstream's file, drop the `KTQI_BUILD_ID` line from `target_compile_definitions(ktqi
    ...)` and put back the `set_property(SOURCE rows.c ...)` block below it. First check that `rows.c` is still
    the only reader (`git grep KTQI_BUILD_ID`). Drop this change if upstream scopes the id itself.
  plugins/libr4d_nemochonk/r4d_gemm_i8a8_nemo.hip: upstream's, less one always-true `__HIP__` test that
    `gpu_kernel_audit` refuses in a .hip file; the code compiled is the same.
  plugins/libr4d_nemochonk/r4d_rows.cpp: upstream's concurrency rule for overlap collectives beside
    Brilliance's serialized init rows; `mtp_couple_propose` and the KFD bypass merged cleanly.
  plugins/libr4d_nemochonk/r4d_dsa_score_prefill.hip, r4d_router_sigmoid_fused.hip, r4d_mtp_fused.hip,
    plugins/libr4d_bailing/r4d_rows.cpp, tests/libr4d_bailing_gpu_test.hip: upstream's code with Brilliance's
    existing lines kept.
  plugins/libr4d_nemochonk/tests/libr4d_nemochonk_claim_test.cpp: 50 schemas (upstream's 49 plus
    `mtp_couple_propose`), 280 kernels (187 plus 93 host twins), 289 with IQ8R; the IQ8R child check runs in a
    process started through the compat `posix_spawn` on Windows, as there is no `fork`; the relu2 and GDP
    update claims expect Brilliance's serialized flag, as those rows have an init.
  plugins/libr4d_nemochonk/tests/libr4d_nemochonk_gpu_test.hip: the new TP4/TP8 host-twin and Nano collective
    tests skip on Windows below four (or eight) cards, like the other loopback tests.
  plugins/libr4d_museglimmer/tests/libr4d_museglimmer_gpu_test.hip: the two- and four-rank loopbacks skip on
    Windows (they also run the P2P forms).
  plugins/ktqi/tests/ktqi_moe_host_test.cpp, tests/test_moe.hip: the ragged-blob buffers use `_aligned_malloc`
    and `_aligned_free` on Windows (the UCRT has no `posix_memalign`).
  common/ktq_arch/rad_block_moe_q_ktq.h: upstream's, plus Brilliance's `glm_router_base`.
  plugins/nemochonk_ktq/nemochonk_ktq.cpp: upstream's `try_read2` and `declare_weights` structure and startup
    note over Brilliance's ML5 names (`nm.ckpt`, `ml5_linear_base`, the new MTP shortcut-MoE `fc1` included).
  plugins/nemochonk_ktq/rad_block_wide_resid.h: now upstream's bytes; upstream adopted optional declarations
    with `rad_op_resolved`, so Brilliance's `declare_ops` split is gone.
  plugins/nemochonk_ktq/rad_block_gdp.h, rad_block_latent_moe_ktq.h, rad_block_sdsa.h: upstream's, plus
    Brilliance's delta (ML5 names, the stock `gdp_update` fallback only with the 22-operand schema, the relu2
    rotated fusion and latent all-reduce probe, the fused o_q epilogue off by default on Windows).
  plugins/nemochonk_ktq/tests/nemochonk_ktq_test.cpp: the SDSA row-shard tests turn the fused o_q epilogue
    on for their run on Windows, as they check its exchange ops; the three stock `gdp_update` fused22
    fallback cases expect none when the installed schema has 13 operands.
Outside this folder: `plugin/nemosand/overlay.py` anchors on upstream's renamed `try_read2`;
  `tests/nemochonk_ktq_h385_test.cpp` accepts the three fused forms above and allows `norm_eps` on
  `nemo_gdp_update_rsplit` (its schema takes it; the 13-operand stock `gdp_update` still never gets it);
  `win/upstream/upstream-paths.tsv` lists the 7 new files; REFERENCE.md lists the 20 new KTQ settings and
  the new defaults.

## ktq-2.11.0-r0.7.2, 2026-12-20

[keptn42/radiance-ktq](https://codeberg.org/keptn42/radiance-ktq/src/tag/ktq-2.11.0-r0.7.2) at tag
`ktq-2.11.0-r0.7.2` (tag object `63d8095e`), `c4ce448c2bc5f0efe5b0f85a56ba43dce7711b4f` (Radiance v2.11.0,
ABI 52), Apache-2.0 (exllamav3's trellis code MIT). Every part of this folder was on this tag until r0.7.4. A
drop-in point release on r0.7.1; containers are not re-converted. A three-way merge of `62198b7d..c4ce448c` over the paths in
the file map (12 upstream commits; 44 files changed, 33 of them in the map): 12 files taken as upstream's bytes
(ours equalled r0.7.1's), 2 new files, 14 clean merges and 5 resolved by hand, listed below. NOTICE, LICENSE
and the folder list are unchanged. The other 11 files are outside the map: `plugins/deepseek41_ktq` (the TP4
`ar_pcn_world` collective-deadlock fix and the vision-group fix), `plugins/libr4d_hy4flash` (a schema probe),
`radiance-target.json` (two deepseek41 ggml entries), CI, CHANGELOG, `docs/` and `examples/`.

- `plugins/nemochonk_ktq`, `plugins/libr4d_nemochonk`: Round 10 (#416). The fused WHT6 TP2 prefill
  all-reduce plus wide-residual write and read (new `r4d_ar_wres_wht6.hip`; three schemas, five rows, used only
  when the wire is not exact), the fast DSA token-score prefill row (new `r4d_dsa_score_prefill.hip`), the stock-shaped
  MQA sparse row, kpar2, MXFP4 and GDP tunings, MTP `dense_prep`, and the opt-in lane-1 prefill overlap
  `RADIANCE_NEMO_PREFILL_OVERLAP` (off unless set; Brilliance does not set it). Decode all-reduces may now return
  `RAD_LINK_ENDED` when the launch is handed a `link_gate`.
- `plugins/ktqi`, `common/ktq_arch`: MoE decode tuning and 53.5 MiB a card less scratch (the dead `H_A8`
  buffer), helper clean-ups, the DFlash2 `fc` shard comment.

Windows notes for r0.7.2:
  `RAD_LINK_ENDED` cannot happen on Windows. Only the AQL backend (`core/device/aql.cpp`, not built here)
    hands a launch a `link_gate`, and the nemochonk and museglimmer all-reduce kernels pass it on only when
    `in->host` is 0, so the host-mailbox twins Windows selects never end early.
  The five WHT6 rows use `ar_wres_write_init` with one P2P constraint, so each gets a host-mailbox `_host`
    twin like the r0.7.1 rows (23 twins in all), which Windows' p2p-off TP2 selects. Their kernel reads the
    peer through the `r4d_archk` staging mirror in host mode, and its local pack buffer is plain `hipMalloc`. No chained or P2P-only
    path is taken without a host fallback; the wide-residual block still falls back to local
    `wres_write_read*` when no fused row resolves.
  `RADIANCE_NEMO_PREFILL_OVERLAP` stays opt-in.
  Checked 2026-12-20 on two R9700s with `--debug-graph` selection tables (p2p off): NemoChonk Nano TP2
    resolves its 5 collectives (6 with MTP) to libr4d_nemochonk `_host` twins, and a `tp-wire: wht6` copy adds
    the three WHT6 schemas' `_host` twins (9 in all); Muse Glimmer h650 and h700 resolve `muse_ar_post_norm_add`
    and `muse_ar_sandwich_norm` to libr4d_museglimmer's `_host` twins. No collective of either library
    resolved to a P2P row.
  Model checks on r0.7.2 (2026-12-20, R9700, -20% / -20 mV / 2518 MHz): Muse Glimmer 1.5 KTQ m500 (one card), h650 and h700 (TP2,
    buses 3 and 9; h700 through its new `muse-glimmer-1.5-30b-ktq-2card-h700` profile) pass the release kit's
    text, tools, thinking, picture and video checks, a system role, thinking at high, low and xhigh, and DFlash2
    drafting, peaking at 31.05 GiB (one card) and 30.98 GiB a card (TP2). NemoChonk Nano h385 TP2 (with and
    without MTP, an 807-token prompt), Qwen4-35B KTQ m464 (both profiles), Hy4-flash EXL3 m300 TP2 (all four
    profiles) and m410 TP4 `-b32` (bus 32 at 25.74 GiB loaded, 30.18 at its peak), Ling Sante EXL3 m300 TP2 (both) and TP4 `-b32` (bus 32
    at 17.16 GiB loaded, 17.90 at its peak), and Flash-Next TP2 with libr4d_nemochonk in its kernel list (KTQ issue #404) each load and
    answer. The three delta libraries' device tests pass on one card (the one-GPU 2-rank loopbacks skipped).
  Thinking on Muse Glimmer 1.5 (the KTQ files and U5 alike): the template has no off switch, and the profiles
    no longer map none or minimal to low (2026-12-20). Measured: `enable_thinking: false` reasons
    as at the profile's high; `reasoning_effort` none and minimal reason as at xhigh, the template's own default
    (the server sends no effort for them); both are accepted and answered, with the reasoning parsed apart.

Brilliance changes made at this merge, one line each (the r0.7.1 and r0.7.0 lists below still hold):
  LLP64: `r4d_ar_wres_wht6.hip`, `r4d_dsa_score_prefill.hip` and `r4d_plugin.h` (its new `NemoArWht6Handles`,
    shared by host and device: `stage`, `max_numel`, `slot_bytes`, `scale_off_bytes` are `int64_t`, not `long`)
    carry the `Modified for Brilliance on Windows (LLP64)` line; the 14 clean merges kept their existing ones.
  plugins/libr4d_nemochonk/CMakeLists.txt: Brilliance's, with the two new sources.
  plugins/libr4d_nemochonk/tests/libr4d_nemochonk_claim_test.cpp: 41 schemas (upstream's 40 plus
    `mtp_couple_propose`), 97 kernels (74 plus 23 host twins); upstream's new loop with Brilliance's
    concurrency rule (collective and init rows are not concurrent).
  plugins/libr4d_nemochonk/tests/libr4d_nemochonk_gpu_test.hip: upstream's new MQA and DSA tests run; the new
    one-GPU 2-rank `r10_ar_wht6` loopback is skipped on Windows like `stufe2_collectives_and_zskip`.
  plugins/nemochonk_ktq/nemochonk_ktq.cpp: upstream's startup note (with `prefill_overlap`) over Brilliance's
    ML5 names.
  plugins/nemochonk_ktq/rad_block_wide_resid.h: upstream's WHT6 block (guarded by `rad_op_resolved`);
    Brilliance's optional declarations kept, and the fused branches no longer declare their own all-reduce
    fallback (upstream's later `!op_ar_fallback` branch declares it once).
  plugins/nemochonk_ktq/tests/nemochonk_ktq_test.cpp: upstream's, with the SDSA row-shard test setting
    `RADIANCE_NEMO_SDSA_FUSED_OQ=1` on Windows, where the fused o_q epilogue is off by default.
Outside this folder: tests/nemochonk_ktq_h385_test.cpp (Brilliance's) refuses stock
  `ar_wres_write_read_had_quant_i8g`, as libr4d leaves those rows out on Windows, and accepts any of the three
  fused read forms; REFERENCE.md lists the 36 KTQ settings r0.7.1 and r0.7.2 read.

## ktq-2.11.0-r0.7.1, 2026-12-20

[keptn42/radiance-ktq](https://codeberg.org/keptn42/radiance-ktq/src/tag/ktq-2.11.0-r0.7.1) at tag
`ktq-2.11.0-r0.7.1`, `62198b7d6a81e4695ebefc16ce6bd04a1dd04c8c` (Radiance v2.11.0, ABI 52), Apache-2.0
(exllamav3's trellis code MIT). Every part of this folder was on this tag until r0.7.2. A three-way merge of
`a7f42cac..62198b7d` over the paths in the file map (48 upstream commits, 115 files): 64 files taken as
upstream's bytes (ours equalled r0.7.0's), 8 new files, 17 clean merges and 25 resolved by hand, all
listed below. No folder was added or removed upstream; `radiance-target.json` stays 2.11.0, ABI 52.

- `plugins/ktqi`: narrow-N `ks_slices` tuning, multi-suh `ktqi_nt_prep` (new test
  `tests/ktqi_nt_prep_arch_test.cpp`), the `down_gather` `h_a8` bound and ABI guards (#401).
- `common/ktq_arch`, `common/r4d`, `common/ktqimport`: hardened `ktq_hpack`, `r4d_args`, `dflash2` and
  `moe_q_ktq` helpers; DFlash2 shards the rotated int8 `dflash.fc` rows across TP ranks.
- `plugins/museglimmer_ktq`: the rope table, fused gated and tree attention, the fused BF16 logits
  softcap (only for a plain one-plane BF16 `output.weight`), multi-suh prep on the attention inputs and
  the KTQ recipe docs. Its README records the Muse Glimmer 1.5 chat-channel framing issue in stock
  Radiance 2.11.0 (StillDeadcode/radiance PR 1433), which is core work, not this folder's.
- `plugins/libr4d_museglimmer`: 29 kernels (27 plus the two all-reduce `_host` twins), new
  `r4d_muse_attn_gate.hip` and `r4d_muse_tail.hip` (chained gated, tree and GQA attention, the chained
  tail) and `tests/libr4d_museglimmer_schema_probe.cpp`. Its paged attention rows serve the stock ops
  `attn_paged` and `attn_paged_qrow_tree` for any head-128 model with GQA 16, 8 or 4, at priority 75
  (above stock decode, 70) or 65 for GQA 8 (above stock prefill, 60; `5beab99`).
- `plugins/nemochonk_ktq`, `plugins/libr4d_nemochonk`: Round 9 (#406): fused prefill wide-resid, the
  packed 3840 all-reduce, SDSA rows sharded with q and o exchanges, MXFP4 zero-skip, kpar2 GEMM
  (`r4d_gemm_i8a8_nemo.hip`, `r4d_gfx12_occupancy.h`), MTP pruning; READMEs; `draft_ids_remap` pair
  layout. The three new all-reduce rows (packed 3840, SDSA q and o exchange) use `ar_wres_write_init`
  with one P2P constraint, so each gets a host-mailbox `_host` twin, which Windows' p2p-off TP2 selects.
- `plugins/bailing_ktq`, `plugins/libr4d_bailing`, `plugins/qwen4_ktq`: ABI 52 comment and doc
  alignment, dead helpers removed, `mtp-draft-head-q2` documented.

Brilliance changes made at this merge, one line each (the r0.7.0 list below still holds):
  LLP64 headers (17 files: `libr4d_nemochonk/*.hip`, `common/r4d/r4d_ar_seq.h`, the bailing claim test and
    others): upstream's new code, with the existing `Modified for Brilliance` line and int64_t fields kept.
    Upstream's new code in those files had its lone `long` made `int64_t` the same way before the merge;
    the new files have none.
  plugins/libr4d_nemochonk/CMakeLists.txt: Brilliance's, with the new `r4d_gemm_i8a8_nemo.hip` source.
  plugins/libr4d_nemochonk/r4d_rows.cpp: upstream's three new schemas (`ar_wres_write_read_moe_gather`,
    `sdsa_tp2_q_exchange`, `sdsa_tp2_o_exchange_i8g`) beside Brilliance's `mtp_couple_propose`.
  plugins/libr4d_nemochonk/tests/libr4d_nemochonk_claim_test.cpp: 35 schemas (upstream's 34 plus
    `mtp_couple_propose`), 81 kernels (63 plus 18 host twins).
  plugins/libr4d_nemochonk/tests/libr4d_nemochonk_gpu_test.hip: upstream's new kpar2 tests run; the new
    one-GPU 2-rank `stufe2_collectives_and_zskip` test is skipped on Windows like the other loopback tests.
  plugins/libr4d_museglimmer/CMakeLists.txt: the schema probe module is not built on Windows (as in
    libr4d_bailing and libr4d_nemochonk); the GPU test keeps `TIMEOUT 0`.
  plugins/libr4d_museglimmer/tests/libr4d_museglimmer_gpu_test.hip: upstream's new attention and tail
    tests run on Windows; only the 2-rank loopback stays skipped.
  plugins/nemochonk_ktq/nemochonk_ktq.cpp: upstream's new probes (gdp_in, dense and shared up and down, the
    MTP shared-expert base) resolve through `nm.ckpt` and `ml5_linear_base`, as the existing ones do.
  plugins/nemochonk_ktq/rad_block_sdsa.h: rebuilt from r0.7.1 plus Brilliance's delta (ML5 names, the
    fused o_q epilogue off by default on Windows); Brilliance's two comment rewordings give way to
    upstream's text.
  plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h: upstream's `fg8` and its optional wire-6 probe; the
    latent norm asks for `kArAny` (was an exact wire) and still takes the fused all-reduce only when the op
    resolves to a kernel on this rank.
  plugins/qwen4_ktq/qwen4_ktq.cpp, tests/qwen4_ktq_test.cpp: Brilliance's (upstream changed only ABI
    comments); README.md: upstream's, without the `f32-residual` lines, which are not built here.
Outside this folder (r0.7.1 needs it): core/plugin/loader.cpp leaves `libr4d_museglimmer.dll` out of
  automatic discovery, as it does `libr4d_nemochonk.dll`. Its new attention rows would otherwise take
  stock `attn_paged` from every head-128 GQA 16/8/4 model when a profile names no kernel list.
  `win/dashboard/model_plugins.py` names it for Muse Glimmer (KTQ_DELTAS, unchanged), and
  tests/shipped_plugins_test.cpp checks that stock discovery does not load it.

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
  plugins/nemochonk_ktq/rad_block_gdp.h: check the canonical GDP operand count before
    declaring the optional G128 fusion. ABI 52 here has the 13-operand schema and rejects
    the 22-operand variant's norm_eps parameter even on optional declarations.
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
`ktq_add_claim_test` targets. At r0.7.0 Brilliance's loader discovered `libr4d_museglimmer.dll` by itself:
its ops were its own names and shadowed none of libr4d's. From r0.7.1 it does not (see above).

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
  (ktq-2.11.0-r0.7.1 adds files inside these folders and no new folder.)
Not taken: plugins/libr4d_qwen4moe and plugins/libr4d_qwen4_prefill (serve only an experimental profile,
  2026-12-19), plugins/libr4d_hy4flash, plugins/libr4d_ricursive, and keptn's other architecture
  plugins (qwen35_ktq, gemma4_ktq, hyv4flash_ktq, deepseek41_ktq, nemotronh_ktq, nemotron35_embed_ktq,
  nemotron35_decision_ktq, ricursive_ktq, ktquant). Adding any of them is new scope.
  Also not taken: common/ktq_arch/rad_block_ministral3_ktq.h (used only by the nemotron35 plugins above) and
  plugins/nemochonk_ktq/rad_block_vision.h (the Pixtral tower; NemoChonk is text only on Windows).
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
    stamp); keptn's plugins/ktqi/CMakeLists.txt differs only in the build id's scope (listed under r0.7.4, at
    the top). It adds the two museglimmer plugins after
    libr4d_nemochonk.
  The libr4d_museglimmer and qwen4_ktq changes are listed under ktq-2.11.0-r0.7.0 at the top.
Dropped at ktq-2.9.0-r0.6.10, now upstream's own: the bailing_ktq history gather bound by max_tok; the
  qwen4_ktq quote includes of rad_qsa.h / rad_block_ple.h (and the CMake include path to
  arch/qwen4exp_fp8 that served them: upstream vendors both headers now); rad_qsa_ktq.h's second
  qsa_work_bkey_tail and its `block_size` parameter (upstream leaves the fusion to the vendored
  QsaIndexer, whose schema has no `block_size`), with qwen4_ktq_test's matching undeclared marker; and
  rad_block_moe_q_ktq.h's calib_dir() argument.
