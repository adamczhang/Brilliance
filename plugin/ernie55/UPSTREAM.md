# plugin/ernie55: RadianceErnie55

The source pin below describes upstream, not DLL compatibility. Rebuild Windows plugins with
the matching [Brilliance SDK ABI 2](../../win/PLUGINS.md) on Radiance ABI 54.

Radiance 2.14 splits the stock hyper-connection implementation across `r4d_hc_bf16.hip` and
`r4d_hc_bf16_tiled.hip`. ERNIE builds both with `r4d_hc_bf16_common.h`. Its private int8 GEMM
launchers flatten the prefill grid for the shared `r4d_gemm_8a8_prefill.h` tile.

Brilliance's port of Code000-211's ERNIE-5.5-Flash work, kept as the fork keeps it so the next release of
the fork can be taken as a near drop-in (`win/PLUGINS.md`, section 5, "Rules for a new port").

## Upstream

- **Repository:** https://github.com/Code000-211/RadianceErnie55 (Apache-2.0; `NOTICE` records it).
- **Branch:** `main`, with the open pull requests by Pearcenator taken where listed below.
- **Base:** `90290c6aa048452fd089efb58fe3e28c898bc5ae`. This is a local merge, not a commit on GitHub:
  the fork's `main` at `872fcbafa01368440d46aaa7e36a1fafa52556b0` with the heads of PR #8
  (`1f3094f3033b`), #10 (`d0bed245b35c`), #11 (`5df44a906059`) and #13 (`34ab3ca5db90`) merged in that
  order. To recreate it in a fresh clone: fetch `pull/<n>/head` for each, check out `872fcbaf` and
  `git merge` the four heads in order. (PRs #7, #9 and #12 were fetched and are not taken; see "Not
  ported".)
- **Taken on top of the base, in part** (2026-12-14, against `872fcbaf`, not the base, because both pull requests
  branch from `872fcbaf`; see "PRs #15 and #16" below):
  - PR #15 (`9b2fb4b5f10f`, the same change as Radiance PR #1221, `2ba9f408a46a`): the second lane's stream at
    high priority, here an opt-in (`BRILLIANCE_LANE1_PRIORITY`).
  - PR #16 (`1930fe4e5150`): the 8-byte activation loads in `quant_act_fp8`, shared with
    Radiance PR #1225 in libr4d. Its chained-launch parts are not taken.
- **Radiance version and ABI:** the fork branches from Radiance 2.9.0's tree (`ec513b3`, the tree of
  upstream `acd90986`), `RAD_ABI_VERSION` 50 at the original port.
- **The plugin's own files** last changed upstream in `7bb10b8` (`libr4d_ernie55/CMakeLists.txt`,
  `libr4d_ernie55/r4d_ernie55_rows.cpp`).

## What this folder holds

```
plugin/ernie55/
  UPSTREAM.md              this file
  merge_upstream.py        takes a newer fork commit (below)
  overlay.tsv              reviewed build inputs and reasons for each replacement
  libr4d_ernie55/          the fork's libr4d_ernie55/: the kernel library ERNIE-5.5's profiles name
  libr4d/                  the fork's libr4d/ files that differ from Brilliance's libr4d (overrides)
```

The fork builds `libr4d_ernie55` from its own `libr4d/` folder, which carries its ERNIE kernels. Brilliance's
`libr4d/` stays as it was before the port, byte for byte, and the ten `libr4d` files the fork changed for
ERNIE sit in `plugin/ernie55/libr4d/`. At configure time [overlay.tsv](overlay.tsv) selects the shared
files, nine replacements and the private `r4d_hca_mf.hip` to stage alongside the adapted fork rows in
the build tree. Quoted includes resolve as in the fork's single folder. The helper checks the stock
peers, transitive headers, build wiring and stock rows against the reviewed blob IDs without staging
those dependencies. ERNIE has no row generator.

The plugin builds into `<build>/radiance_home_ernie55` and installs to `share/radiance-ernie55`, a plugin
home of its own. `win/serve.ps1` puts that home first on the search path only for a profile whose
`kernels:` list names `libr4d_ernie55`; other models never load it.

## File map (fork path -> Brilliance path)

Plugin files:

| Fork | Brilliance | State |
|---|---|---|
| `libr4d_ernie55/CMakeLists.txt` | `plugin/ernie55/libr4d_ernie55/CMakeLists.txt` | changed (below) |
| `libr4d_ernie55/r4d_ernie55_rows.cpp` | `plugin/ernie55/libr4d_ernie55/r4d_ernie55_rows.cpp` | changed (below) |
| `libr4d/r4d_ds41_walk.h` | `plugin/ernie55/libr4d/r4d_ds41_walk.h` | unchanged |
| `libr4d/r4d_ds41_walk.inc` | `plugin/ernie55/libr4d/r4d_ds41_walk.inc` | unchanged |
| `libr4d/r4d_ds41_walk_shapes.inc` | `plugin/ernie55/libr4d/r4d_ds41_walk_shapes.inc` | unchanged |
| `libr4d/r4d_latent_mqa_wmma.h` | `plugin/ernie55/libr4d/r4d_latent_mqa_wmma.h` | LLP64 sweep only |
| `libr4d/r4d_ds41_walk.hip` | `plugin/ernie55/libr4d/r4d_ds41_walk.hip` | LLP64 sweep only |
| `libr4d/r4d_hca.hip` | `plugin/ernie55/libr4d/r4d_hca.hip` | LLP64 sweep (`long` literals too) |
| `libr4d/r4d_hca_mf.hip` | `plugin/ernie55/libr4d/r4d_hca_mf.hip` | LLP64 sweep (`long` literals too) |
| `libr4d/r4d_ernie_dsa.hip` | `plugin/ernie55/libr4d/r4d_ernie_dsa.hip` | LLP64 sweep (`long` literals too) |
| `libr4d/r4d_gemm_i8a8.hip` | `plugin/ernie55/libr4d/r4d_gemm_i8a8.hip` | LLP64 sweep; Brilliance's chained-form acquire kept |
| `libr4d/r4d_mla.hip` | `plugin/ernie55/libr4d/r4d_mla.hip` | LLP64 sweep; the WMMA prefill form behind `RADIANCE_MLA_PROJECT_WMMA` |

Files carried at the fork's own path (the fork keeps them outside its plugin too). Each is a three-way merge
of the fork's change into Brilliance's file:

- the architecture: `arch/ernie55/ernie55.cpp`, `rad_block_ernie_dsa.h` (unchanged),
  `rad_block_ernie_dspark.h`, `rad_block_ernie_hca.h` (unchanged), `rad_block_ernie_moe.h`;
- shared blocks the arch calls: `arch/common/rad_block_moe_q.h`, `rad_glm_tp.h`, `rad_linear.h`;
- the op schemas and shapes: `abi/rad_op_schemas.h`, `kernelcommon/rad_gpu_shapes.h`, `docs/OPS.md`;
- the planner and its options: `core/config.cpp`, `core/engine_bringup.cpp`, `core/place/planner.cpp`
  (`--draft-expert-placement vram`);
- libgeneric's router and rows: `libgeneric/gen_common.h`, `gen_router.hip`, `gen_rows.cpp`, `gen_shapes.cpp`;
- the host references: `libref/ref_hca.cpp` (unchanged), `ref_moe.cpp`, `ref_ops.h`, `ref_quant.cpp`,
  `ref_registry.cpp`, `ref_shapes.cpp`; `libavx/avx_cases.cpp`, `avx_check_hand.cpp`, `avx_ernie.cpp`
  (unchanged), `avx_isa.h`, `avx_moe.cpp`, `avx_quant.cpp`, `avx_registry.cpp`;
- the tests: `tests/CMakeLists.txt`, `arch_fakes.h`, `config_test.cpp`, `ernie55_attn_test.cpp`,
  `ernie55_dspark_test.cpp`, `ernie55_ffn_test.cpp`, `ernie55_test.cpp`, `ref_test.cpp`.

`merge_upstream.py` holds this map (`PLUGIN`, `OVERRIDES`, `IN_PLACE`).

## Files Brilliance changed, and why

- **The LLP64 sweep** (every `.hip` above): `long` is 32 bits on Windows, so the fork's `long` offsets and
  strides become `long long`, and literals such as `16l` become `16LL` (`win/tools/llp64_sweep.py`;
  `win/PLUGINS.md` section 7).
- **`libr4d_ernie55/CMakeLists.txt`:**
  - `brl_stage_overlay` stages the declared inputs from the two trees above, not the fork's `../libr4d`.
  - The ten all-reduce and gather units (`r4d_ar_*`) are not built. ERNIE's collectives come from
    `libr4d`, listed after this library in the profiles. Core finds the collectives' gates, mailboxes and
    stall hooks by the DLL's name (`GetModuleHandleA("libr4d.dll")` in `core/engine_ppc.cpp`,
    `win/device/coll_trace.cpp` and `win/device/hipnative.cpp`, all defined in `libr4d/r4d_ar_entry.hip`).
    Brilliance's acknowledged resend exchange lives there too, and the fork's wire changes bypass it.
  - No `R4D_OVERRIDE_UNITS` target: kernel hot reload is not ported.
  - The plugin home of its own (above).
  - The build target joined from `rad_plugin_gpu_targets` (fat gfx1201 and gfx1200), passed as
    `R4D_BUILD_TARGET`.
- **`libr4d_ernie55/r4d_ernie55_rows.cpp`:** the fork's file with its 41 all-reduce rows blanked (line
  numbers kept), `host_init_for` returning no host init for them, `rad_kernel_collective` answering 0,
  and the plugin's description naming libr4d as the collectives' source. Its other rows were taken from
  Brilliance's own ported `r4d_rows.cpp`, so they carry the LLP64 sweep. Because the plugin builds no
  `r4d_ar_*` unit and no `r4d_mla_row_front.hip`, three more changes are needed:
  - `rad_plugin_open` does not call `r4d_ar_env_read`; libr4d reads the collectives' switches.
  - There is no `mla_row_norm_rope_store` row. That kernel is Brilliance's own, not the fork's, and libr4d
    serves it.
  - A local `r4d_ar_max_blocks()` returns 512, the same as `R4D_AR_MAX_BLOCKS`. The fused all-reduce launchers
    in `r4d_fused_quant.hip` and `r4d_rmsnorm_quant_i8.hip` read it; no row reaches them.
- **`r4d_gemm_i8a8.hip`:** Brilliance's chained form issues the weight's first unit before its acquire and
  empties the scalar cache behind it, a fuller form of upstream's #1104 than the fork's; kept.
- **`r4d_quant_act_fp8.hip`** (PR #16): Brilliance's `libr4d/r4d_quant_act_fp8.hip` (LLP64 sweep, the
  full-card cliff rows, `r4d_chain_wait_vec`) with only PR #16's load: a lane reads its four bf16
  columns with one 8-byte load when the row starts on an 8-byte boundary and all four are inside K, and
  with four element loads otherwise. The values are the same, so the codes and scales are the same bits
  (`ernie55_emu_qaf8` holds the two loads to each other). The plugin stages the shared file.
- **`r4d_mla.hip`:** the fork's WMMA prefill form of `mla_project` is an opt-in,
  `RADIANCE_MLA_PROJECT_WMMA=1`. It sums in another order, so it changes bits and is not batch-invariant.
- **`arch/ernie55/ernie55.cpp`:**
  - The two-piece pipelined prefill (`RADIANCE_ERNIE_PIPE`) is an opt-in. Its greedy output left the
    unpiped path's at a 9,240-token prompt.
  - `RADIANCE_ERNIE_AR2_MHC_POST` and `RADIANCE_ERNIE_XP` are fixed off, as they are not ported.
- **`rad_block_ernie_dspark.h`:** the same two fixed-off switches.
- **`rad_block_ernie_moe.h`:** the fix for multi-pass MoE under the per-layer arena. The routed input's
  quantised planes are kept live to the layer's last op, since a later pass otherwise read them after two
  later buffers had taken their bytes. Also the `MoeQ::pass` calls follow Brilliance's signature.
- **The tests:**
  - They read ERNIE's op schemas from `libr4d_ernie55` first, in its own home (`tests/plugin_loader.h`,
    `load_ernie55_schemas`).
  - They pin the fork's default pipe per world, since the pipe is an opt-in here.
  - The long-prefill lint sweep is Brilliance's.
- **Not taken from the fork's libr4d** (Brilliance's `libr4d` versions are what the overlay uses):
  - `r4d_emit.h`: its only change is #1094's kernarg padding for PassTape, which is inert on Windows.
  - `r4d_selftest.cpp`: its ERNIE cases need the fork's libr4d.
  - `r4d_rows.cpp`: the rows live in `r4d_ernie55_rows.cpp`.

## Not ported

- **The all-reduce wire changes:**
  - what they are: coded_u4 and wht12, the 2-rank push-first `ar_mhc_post`, PR #7's windowed exchange,
    PR #12's fused 4-rank `ar_rmsnorm_had_quant_i8g`;
  - where they live: `libr4d/r4d_ar_*`, `kernelcommon/rad_ar_entry.h`, `rad_gpu_ar_*.h`,
    `tests/r4d_ar2_coded_u4_test.cpp`;
  - why: they write peers directly and bypass the acknowledged resend exchange over the host mailbox.
- **Shared libr4d kernels changed for speed:** the fork's edits to `r4d_moe.hip`, `r4d_moe_iqr.hip` (PR #9's
  zero-flat and zero-spill forms), `r4d_moe_gather.h` (PR #13's `moe_gather10`), `r4d_fused_quant.hip`,
  `r4d_hc_bf16.hip`, `r4d_quant_act_fp8.hip` (beyond PR #16's loads, above), `r4d_iqr_dec.h`,
  `r4d_gemm_8a8_prefill.h`, and the common
  headers (`r4d.h`, `r4d_args.h`, `r4d_common.h`, `r4d_launch.h`, `r4d_plugin.h`, `r4d_quant_args.h`,
  `r4d_gemm_args.h`, `r4d_chain.h`, `r4d_shapes.cpp`). The plugin compiles Brilliance's versions.
  - Now that ERNIE has a library of its own, any of these could come in as overrides here without
    touching other models; each is an A/B candidate with a GPU bit check.
- **libgeneric speed forms:** the vec8 binary ops (`gen_model_bf16.hip`), `gen_attn_res.hip`, `gen_mhc.hip`,
  `gen_encoder_bf16.hip` and `gen_chain.h` (shared by other models).
- **The next-layer expert prefetch (XP):** `core/runtime/xprefetch.*`. Windows' HIP backend has no
  staging stream for it.
- **AQL chaining:** `core/device/aql_blit.hip`, `chain_kernel.h`. Windows does not use AQL chaining.
- **Outside a kernel port:** the TTC server (`core/server/ttc.*` and the server changes), kernel hot
  reload (`core/plugin/reload.cpp`, `cmake/rad_kernel_override.cpp`, `tests/override/`,
  `tests/kernel_*`), the KV compactor (`core/mem/kvcompact.*`), the arena ring (`core/runtime/arena.*`),
  the scheduler and fleet changes, the CI workflows and scripts, and the `r4d_emu` test bench.
- **The fork's configs** (`configs/ernie55_*.yaml`) are replaced by Brilliance's profiles, which name
  `kernels: libr4d_ernie55,libr4d[,spechub]`.

## PRs #15 and #16

Both are against the fork's `main` at `872fcbaf`, so they were compared with that commit, not with the base: at
the base, PR #8's `r4d_chain_wait_vec` is already in `r4d_quant_act_fp8.hip`, and PR #16's file carries `main`'s
plain `r4d_chain_wait` there, an apparent reversal that is only the older starting point. Their CI workflow
and script changes (`.github/workflows/radmath-*`, `scripts/ci/*`) are not taken.

- **PR #15 / Radiance PR #1221** (`core/runtime/ctx.cpp`, `Ctx::lane_init`): the fork creates the second lane
  with `rad_stream_create(&lane1_, 1)`. Brilliance asks for high priority only with
  `BRILLIANCE_LANE1_PRIORITY=high` (REFERENCE.md), and keeps normal priority otherwise, because:
  - HIP on Windows has so far accepted stream priorities and ignored them (`win/device/hipnative.cpp`,
    `n_stream_create`), so any gain has to be measured on the cards first;
  - the second lane is core's, not the plugin's: Gemma 4, the GDN block and `rad_arch.h` put their overlap
    work there too, so a default change would reach every model.
  `core/runtime/ctx.cpp` is not in `merge_upstream.py`'s map: a later fork change to it is listed as
  unmapped, to classify by hand.
- **PR #16** (`libr4d/r4d_gemm_iqr.hip`, `libr4d/r4d_quant_act_fp8.hip`):
  - Taken: the 8-byte loads in `quant_act_fp8_body`, from the shared kernel above.
  - Not taken: the IQR GEMMs' first weight fetch before `r4d_chain_wait` (`r4d_gemm_iqr.hip`, which
    libr4d_ernie55 does not build either) and the chained `quant_act_fp8` up to 512 rows instead of 64.
    Both act only on a chained launch, and Windows makes none (`win/device/hipnative.cpp`, `chains`).
  - A three-way merge of `872fcbaf` to PR #16 into Brilliance's file gives the shared file exactly, with one
    conflict: the 512-row line, settled as Brilliance's.

## Taking a newer fork commit

```
git -C <fork clone> fetch origin
python plugin/ernie55/merge_upstream.py --fork <fork clone> --new <commit>          # dry run: a report
python plugin/ernie55/merge_upstream.py --fork <fork clone> --new <commit> --write  # merge in place
```

The script three-way merges each mapped file the fork changed since the base. It leaves conflicts marked
`<<<<<<< brilliance` and lists two kinds of file to check by hand:
- files the fork changed that this port does not map, to take as an override, a new mapped file, or leave
  out;
- any all-reduce row the rows file would now register.

Afterwards:
1. Run `win/tools/llp64_sweep.py` over the merged files, then check them with `cxx-check.ps1`.
2. Review [overlay.tsv](overlay.tsv) against the units, all SIMD levels and their includes. Compare
   changed stock peers and `libr4d/r4d_rows.cpp` with the fork, keeping shared fixes out until reviewed.
   Update the [reviewed pairs](../../win/upstream/upstream-pairs.tsv) and this file's base and map.
3. Build, check Ninja's dependencies against the map, run the ERNIE tests and the lint sweep, and run
   the ERNIE proofs on the cards.

When reviewing later fork changes, keep the shared quantiser's `r4d_chain_wait_vec` and its 64-row
chained limit. Radiance PR #1225 already supplies the same 8-byte loads.

## Licence

Apache-2.0, as Radiance (the fork's `LICENSE`). The fork's `NOTICE` is Radiance 2.9.0's, unchanged, and
Brilliance's `NOTICE` already carries it; Brilliance's `NOTICE` also credits Code000-211's RadianceErnie55
and Pearcenator's pull requests.
