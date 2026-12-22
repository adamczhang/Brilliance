# RadianceTP4-Lab NemoChonk Flash plugin (Pearcenator)

[Source at 871d5a108c57b4567c498235166fddc50e244142](https://github.com/Pearcenator/RadianceTP4-Lab/tree/871d5a108c57b4567c498235166fddc50e244142)
by Pearcenator, branch `main`, Apache-2.0 (Radiance v2.11.0, `127f1647`, Radiance ABI 52, the same base as
Brilliance). Taken 2026-12-20 for Pearcenator's
[NemoChonk-Flash-422B-IQ3R-RAD](https://huggingface.co/Pearcenator/NemoChonk-Flash-422B-IQ3R-RAD) container
(`nemochonk-flash-422b-iq3r-s.rad`). The plugin is [plugin/nemochonk](../nemochonk/UPSTREAM.md)'s graph plus
the parts of the fork that container needs. The fork's Flash work is in its commits `60008d49` (Stage 1A:
architecture, quantization, draft vocabulary), `0c3db64d`, `54ff0146`, `28b73c27`, `f1cecf27`, `a7832502`
and `b5e7aa84`.

## Why it is not the fork's graph

The first port took the fork's whole `arch/mistrallarge5`. It let `mqa_attn_sparse` write the int8 codes the
attention output reads, and on Windows `nano_r4d` serves that op with a kernel that never writes them. The
plugin was then rebuilt on plugin/nemochonk's sources, whose attention block keeps a separate quantiser, so that
nothing but the parts below differs from a graph Windows already runs.

The first port's wrong answers on 2026-12-20 do not say whether the rest of its graph was right. Every load that
day ran on a `libr4d` router that ignored Flash's `bias_space=logit`, and plugin/nemochonk answered wrongly on it
too. The first port was not run again after that fix. [STATUS.md](STATUS.md) has the runs.

## What it adds to plugin/nemochonk

| Part | Where |
|---|---|
| `gdp_out`'s own int8 scale group (128 columns beside a 256-column trunk) | `mistrallarge5.cpp`, `probe_linear_forms`, passed to `GdpQ::buffers` |
| `ffn_latent_out`'s own int8 scale group (128) | `probe_linear_forms`; `NemoChonkMoe::Config::ln_g8` |
| Routed experts as rotated 3-bit and 4-bit trellis codes, or rotated int8, with rotated int8 activations at a scale per 128 | `probe_linear_forms`; `NemoChonkMoe::Config::expert_a8`; the shared `MoeQ` and libr4d's `moe_gemm_iqr` |

The int8 head needs nothing: plugin/nemochonk already reads one. Text only, BF16 KV, as plugin/nemochonk.
On a container plugin/nemochonk serves, the declared graph and every step's issue calls are that plugin's.
`tp4lab_mistrallarge5_test` compiles both and compares their fingerprints on an IQ8R Flash layout.

## File map

| Here | From |
|---|---|
| `arch/mistrallarge5/mistrallarge5.cpp` | `plugin/nemochonk`'s, each changed hunk tagged `Brilliance:`; `probe_linear_forms` follows the fork's `probe_trunk` |
| `arch/mistrallarge5/rad_block_latent_moe.h` | `plugin/nemochonk`'s, each changed hunk tagged `Brilliance:`; `expert_a8` and `ln_g8` follow the fork's `Config` |
| (included) `rad_block_gdp.h`, `rad_block_sdsa.h`, `rad_block_wide_resid.h`, `rad_block_ml5_mtp.h`, `rad_ml5_linear.h`, `chat.h` | `plugin/nemochonk/arch/mistrallarge5`, one source for both plugins |
| `data/recipes/nemochonk-flash-iq3r-s.recipe` | the fork's, unchanged, a record of the container's recipe; Windows does not convert it |
| `../../tests/tp4lab_mistrallarge5_test.cpp` | Brilliance's; the IQ3R-S fixture follows the fork's `tests/mistrallarge5_test.cpp` |

## Home, routing and kernels

- `CMakeLists.txt` builds `arch/mistrallarge5/mistrallarge5.cpp` as the target `mistrallarge5_tp4lab`, file
  `mistrallarge5.dll`, into `<build>/radiance_home_tp4lab/architectures`, shipped as
  `share\radiance-tp4lab\architectures\mistrallarge5.dll`, the Looper's pattern.
- The DLL keeps upstream's stem, so it claims what plugin/nemochonk's claims (`mistrallarge5`, `""` and
  `w8a8_fwht128`). Two stems with one claim would be refused, so it shadows the stock one only from its own
  home. `win/dashboard/model_plugins.py` puts that home first only for a profile with
  `# brilliance-plugin: tp4lab` or an explicit `-Plugin tp4lab`; it is never detected automatically, since
  the header matches every Flash IQ8R container too. Every other NemoChonk file loads plugin/nemochonk, and
  that plugin's refusal of a per-linear group container stays in place for a profile without the directive.
- Kernels: the stock home's `nano_r4d,libr4d,libgeneric,libavx,libref`, in that order. No kernel library is
  taken from the fork, and no shared file, ABI or op schema is changed.

## What is left out of the fork

- Its graph form of the mixers, the wide residual, the MTP head and the dense and shared FFNs: fused
  quantisers, the dense and shared expert split over the ranks, the lane-1 overlap, the two-card fused
  collectives and the expert width split. These are speed. plugin/nemochonk's forms run instead.
- Its shared changes (`abi/rad_op_schemas.h`, `arch/common`, the builder, `libr4d`, `libgeneric`, `libavx`,
  `libref`, `tools`): op schemas that existing plugins read stay as they are, and the rest is speed,
  calibration or the draft-vocabulary shortlist.
- Vision (Pixtral), FP8 KV, `configs/tp4-nemochonk-*.yaml` (Linux presets) and every DS41, Glimmer, benchmark
  and CI commit.

## Limits

Four R9700s, one process, the settings of
`win/profiles/experimental/nemochonk-flash-iq3r-4card.yaml` only (one session, 16,384 tokens, drafting off,
the drive tier on so the experts split expert-parallel). They passed one functional load, recorded in
[STATUS.md](STATUS.md). The MTP head declares in the tests; no drafting profile ships.

## Licence

Apache-2.0: the fork's `LICENSE` is the same text as Brilliance's. The fork has no notice of its own: its
`NOTICE` at this commit is Radiance v2.11.0's, byte for byte. Brilliance's root `NOTICE` carries Radiance's
current notice and, after it, credits Pearcenator's RadianceTP4-Lab. `win/licenses/THIRD-PARTY.md` names the
shipped DLL and the recipe file.

## Updating

When `plugin/nemochonk/arch/mistrallarge5` changes, three-way merge its `mistrallarge5.cpp` and
`rad_block_latent_moe.h` into the two copies here (`git merge-file ours base theirs`), keeping each hunk
that exists only here; the included headers need nothing. Then run `tp4lab_mistrallarge5_test`,
`mistrallarge5_test` and a run with `debug-graph: true` on the container, which prints the declared graph and
exits: every weight name must resolve and every op must have a kernel.
