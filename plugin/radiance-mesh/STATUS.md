# radiance-mesh on Windows

Use this plugin for pruned NemoChonk Flash 422B with variable expert widths.
Choose [IQ3R-S](../../win/profiles/nemochonk-flash-pruned-4card.yaml) or
[IQ3R GPTQ](../../win/profiles/nemochonk-flash-pruned-iq3r-gptq-4card.yaml).
The [model guide](../../docs/NEMOCHONK.md#pruned-iq3r-s) compares first-request
and median decode, BetterBench and the optional drafting vocabulary.

## Serving

Each profile uses four cards, one process per card, one 32,768-token session
and a 2,048-token prefill batch. Both accept text, tools and pictures. Pixtral
stays in host RAM. For IQ3R-S the host pool is 52 GiB with BF16 KV. GPTQ uses
54 GiB with FP8 KV. Allow additional RAM for the engine and Windows.

Both profiles split each expert across all four cards by width. Keep
`nemochonk-flash-expert-profile.json` beside the YAML files. It ranks experts
for initial placement. During generation, experts can move between pinned RAM
and VRAM. For more repeatable text, set `deterministic: true` in a copy of the
profile. The [memory guide](../../win/MEMORY.md) covers streaming separately.

## Selecting the plugin

Set `# brilliance-plugin: mesh` in the profile and use
`kernels: libr4d_mesh,nano_r4d,libr4d,libgeneric,libavx,libref`.
The supplied profiles use three MTP drafts and suffix reuse.
For coupled drafting with a ranked vocabulary, follow the model guide and add
`spechub` after `libr4d`.

## Plugin options

Set options under `plugin-options.mistrallarge5`. For example, the pruned profiles
override the plugin default with `expert-split: width`.

| Option | Values | Default | Use |
|---|---|---|---|
| `expert-split` | `experts`, `width` | `experts` | Whole experts on each card, or every expert cut across the cards by width |
| `mtp-draft-head-q2` | `auto`, `on`, `off` | `on` | Drafts over a two-bit copy of the head when the container has one (`mtp.draft_head.weight`). The pruned container has none, so it drafts over the full head |
| `draft-vocab` | a file | none | Ranked token ids the drafter may propose. The output does not change |
| `draft-vocab-rows` | a number | 49152 | How many of those ids to use |

## Environment

| Variable | Effect |
|---|---|
| `RADIANCE_ML5_WRN_FUSE=0` | Turns the fused wide-residual junction off, for an A/B |
| `RADIANCE_ML5_MOE_ROWS=<n>` | Rows an expert step takes at a time. Accepted from 1 to below the batch size, otherwise ignored; read from the code, no test covers it |

## Engine settings

| Setting | State |
|---|---|
| `kv-cache-dtype: bf16` or `fp8` | The pruned IQ3R-S profile selects BF16 and GPTQ selects FP8 |
| `num-speculative-tokens` | Plain drafting is carried by one process per card |
| Coupled drafting and traversal | Optional on both pruned Flash profiles with spechub and a ranked token shortlist |
| Host prefix cache | The engine apportions the tier across card processes. These profiles leave it off |
| Expert placement | Fixed with `deterministic: true`. Dynamic placement also works with one process per card |

## Differences from the upstream kernels

These operations run separately on Windows. The individual performance costs are unknown.

| Fused upstream | Runs here as | Upstream's own figure |
|---|---|---|
| All-reduce with the residual write and the next norm | A plain all-reduce, then the fused one-card junction | Prefill about 1% (PR 1592) |
| Gather or all-reduce with a norm and quantiser, in the expert path | Separate collective, norm and quantiser | None stated |
| `gdp_update` with its convolution, split and gate | Separate operations around the plain `gdp_update` | None stated |
| Logit-bias router with the expert scatter | Router, then scatter | None stated |

The first two need one card to read another's memory, which one process per card does not have on Windows. The
`gdp_update` form can be added in this plugin under a private operation name. The router form is shared code.

## CPU work

The plugin has no thread, OpenMP region or polling loop of its own. The server sets the OpenMP defaults: with one
process per card on 32 logical CPUs, each card process gets a team of 8 and passive waits, and the log says
`process-per-card: OpenMP per rank: team 8, wait PASSIVE`. An `OMP_` or `KMP_` variable set by the user still wins.

No model operation runs on the CPU while serving. The token embedding and off-card experts are pinned in RAM
and read by the cards, and sampling runs on the cards. A `host-only ops` line in the log would mean otherwise.

## Checked without a card

`radiance_mesh_mistrallarge5_test`: upstream's own cases; the pruned layout on four ranks with both expert splits,
with and without drafting, using only operations Windows serves; the same tensors as plugin/tp4lab on the same
container; the router's ranking against upstream's form on the reference kernels; the score layout past 2,048 tokens.
Other operand shapes are checked only by running on a card.
