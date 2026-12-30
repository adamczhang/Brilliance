# radiance-mesh NemoChonk Flash plugin (constantix)

[Source at 5a03e2d0a1fb90f158ed6a696d2b247ab7fa2d9d](https://github.com/constantix/radiance-mesh/tree/5a03e2d0a1fb90f158ed6a696d2b247ab7fa2d9d)
by constantix, branch `feat/ml5-pp2-r212`, Apache-2.0, on Radiance v2.12.1 (`60883f88`, Radiance ABI 52, the same
base as Brilliance). Taken 2026-12-22 for the NemoChonk Flash 422B containers whose expert width varies by layer,
such as gostar77's pruned IQ3R-S. The plugin is the fork's `arch/mistrallarge5` and the kernels it needs, beside
[plugin/nemochonk](../nemochonk/UPSTREAM.md) and [plugin/tp4lab](../tp4lab/UPSTREAM.md). Nothing of it is in `arch/`, `core/`,
`abi/` or the shared `libr4d`. [STATUS.md](STATUS.md) covers the Windows profiles and plugin options.

The fork's `main` contains the source commit since its merge `afdd5f1a5` (2026-12-22). `dd28cd91a` on top of it adds
benchmark results and changes `scripts/bench_mesh_models.py`; no source file differs from `5a03e2d0a`.

## Pull requests the source carries

Numbers are pull requests to Radiance (https://codeberg.org/StillDeadcode/radiance).

| PR | Author | What | Here |
|---|---|---|---|
| 1515 | Nunze | Fused logit-bias router, wide-residual read cache to 6,144 columns | The read cache. The router is in shared code |
| 1537 | gostar | Two messages through one exact collective | The arch's calls; no kernel serves it here |
| 1564 | gostar | Expert width per layer | Yes |
| 1575 | gostar | Bounded all-reduce slots at four ranks | The arch side; the slots are core code |
| 1576 | gostar | One pinned copy of a replicated image tower | No, core code |
| 1591 | gostar | Windowed four-rank gather | No, shared kernels |
| 1592 | gostar | Four-rank all-reduce fused with the residual write | The arch's calls; no kernel serves it here |
| 1595 | gostar | 256-column groups in the fused residual read | Yes |
| 1596 | vick2djax | `row_topk` honours shortlist ids | No, `libgeneric` |
| 1598 | gostar | Drops an unused BF16 activation buffer | Yes |
| 1613 | gostar | Trellis expert kernel fast path | No, shared `libr4d` |
| 1617, 1637, 1638 | gostar | Step clock, copy queue depth, KV reclaim for long prefills | No, core code |
| 1643 | gostar | Image encoder on the stage's lead rank | The arch side |
| 1644, 1645, 1646 | gostar | Image attention, BF16 GEMM sweep, image cache | No, shared code |

The fork also credits Gostar's radiance-nemochonk and Code000-211's NemoArch; the root [NOTICE](../../NOTICE) keeps
both notices. Pearcenator's TP4 junction kernels and their schemas came in with commits `921764e33` and
`28f0cff2b`.

**Not taken: `f1cc25899`** (`7e6df057b` on this branch), which relaxes the barrier between cards in the AQL
queue. It is the subject of Radiance issue 1008, and it is core code.

## File map

| Here | From | Changed |
|---|---|---|
| `arch/mistrallarge5/mistrallarge5.cpp` | the same path | Includes `brl_mesh_compat.h`; reads the pipeline split through it |
| `arch/mistrallarge5/rad_block_gdp.h` | the same path | Fused `gdp_update` only where the ABI has its operands; the decay floor under both names |
| `arch/mistrallarge5/rad_block_latent_moe.h` | the same path | Sets this tree's `router_bias_logit` for the logit-space router |
| `arch/mistrallarge5/rad_block_sdsa.h` | the same path | The indexer's scores as rows by columns (`score_view`), upstream one flat run |
| `arch/mistrallarge5/{rad_block_wide_resid,rad_block_ml5_mtp}.h` | the same path | No |
| `arch/mistrallarge5/brl_mesh_compat.h` | Brilliance | |
| `libr4d/{r4d_gdp,r4d_nemochonk_elem_bf16}.hip`, `r4d_wres_wrn.h` | `libr4d/`, the same names | 64-bit `long` (`win/tools/llp64_sweep.py`) |
| `libr4d/r4d_rows.cpp` | rows and constraints of `libr4d/r4d_rows.cpp`, shapes of `r4d_shapes.cpp`, two schemas of `abi/rad_op_schemas.h` | Collected into one table of 20 rows |
| `../../tests/radiance_mesh_mistrallarge5_test.cpp` | `tests/mistrallarge5_test.cpp` | Without its pipeline case; Brilliance's cases at the end |

Radiance Core supplies the chat and vision headers in `arch/mistrallarge5` and the unchanged
`libr4d/r4d_attn_mqa_sparse_h256.hip` and `libr4d/r4d_quant_pow2_e4m3.hip` sources. Mesh
still compiles those units into its own DLL with its own dispatch recording symbols.
Every other header the kernels read (`r4d_*.h`, `kernelcommon`) and `r4d_keyed.hip` come from this tree.

## Shared kernel contracts

- **The decay floor.** Mesh, Nano and the host kernels read both GDP names.
  `lower_bound` takes precedence over `decay_lower_bound`. The Mesh architecture passes both.
- **The attention's int8 output.** Upstream's `mqa_attn_sparse` also writes the int8 codes its output linear
  reads. `nano_r4d` now refuses those optional outputs. `libr4d_mesh` must be
  ahead of `nano_r4d`; `win/dashboard/model_plugins.py` puts it there whatever the profile lists.

One difference stops the server instead: `nano_r4d`'s `dsa_token_score` and `dsa_token_select` refuse upstream's flat
score run, on the first step past 2,048 tokens of context. Keep `score_view` when updating `rad_block_sdsa.h`.

## Home, routing and kernels

- `CMakeLists.txt` builds the targets `mistrallarge5_mesh` (file `mistrallarge5.dll`) and `libr4d_mesh` into
  `<build>/radiance_home_mesh`, shipped as `share\radiance-mesh`.
- The architecture claims what plugin/nemochonk's claims, so it shadows that one only from its own home. Only
  `# brilliance-plugin: mesh` in a profile, or `-Plugin mesh`, puts that home first. It is never detected.
- The pruned profiles use `libr4d_mesh,nano_r4d,libr4d,libgeneric,libavx,libref` in that order.
  For coupled drafting with a ranked vocabulary, insert `spechub` after `libr4d`.

## What is left out

- The two-stage pipeline (`--pp`), data-parallel attention and expert parallelism over the mesh: core and ABI
  changes. `brl_mesh_compat.h` answers "one stage".
- The fused `gdp_update` (nine more operands than this ABI's schema), the fused logit-bias router (in shared
  `arch/common` and `libr4d`) and the collectives fused with a norm, a quantiser or the residual write. The last need one card to
  read another's memory, which one process per card does not have on Windows. [STATUS.md](STATUS.md#differences-from-the-upstream-kernels).
- `rad-convert --reuse`, configs, benchmarks and documents.

## Updating

Fetch the branch, copy the files above over these, run `python -I win/tools/llp64_sweep.py plugin/radiance-mesh/libr4d`, put
the hunks tagged `Brilliance:` back, and compare the rows and schemas with `libr4d/r4d_rows.cpp`. Then run
`radiance_mesh_mistrallarge5_test`, `shipped_plugins_test` and `dashboard_model_plugins_test`.
