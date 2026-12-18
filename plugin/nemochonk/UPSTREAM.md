# NemoChonk Nano and Flash text plugin

Source [hazyumps/radiance](https://codeberg.org/hazyumps/radiance/src/branch/mistrallarge5)
on branch `mistrallarge5`, Apache-2.0. Reviewed 2026-12-17 at
`7b32124646ebf77201f35560fb063849a089e635` (serial MTP and GDP anchor replay), including
`6c2cd2ca35ed30f8b67f7b2fb9a3b9598ab2136c` (device kernels) and
`5d515384f` (host and converter), based on Radiance 2.10.1
`fb0b4a3cfdf4f810592f1bdb3d02dd1f10fa8949`.
See [upstream discussion](https://codeberg.org/StillDeadcode/radiance/issues/1387).
[PR 1394](https://codeberg.org/StillDeadcode/radiance/pulls/1394) reached
`bbf93b222d9ca589f8c5242030ef29cf65c3dfa1`. Nano H385 uses the separate
[keptn KTQ architecture](../ktq/UPSTREAM.md). Both use this project's device kernels.

## Flash text intake, 2026-12-18

[Flash changes](https://codeberg.org/hazyumps/radiance/pulls/2) by Marek Wyborski,
[mwyborski/radiance-mistrallarge5](https://codeberg.org/mwyborski/radiance-mistrallarge5)
at `c4278ded334ba9e27c81599583a9ed8471ba157e`, Apache-2.0.
Adapted `4319924f` for the eight-head indexer, optional shortcut in the MTP
head, bounded GDP log decay, and selection on logits plus bias. Weights still use
unbiased sigmoid scores. The shared router declarations, generic GPU kernel,
reference and SIMD rows and optional schema parameters implement these rules.
The fused score-space scatter remains disabled for logit bias. GDP kernels live
in this plugin. Regression cases from `d9674ad1` cover the architecture,
sparse attention, reference decay and routing. The Windows preset uses BF16 KV.
The optional MTP preset uses two serial passes. Rotated sparse KV and vision remain unverified.

## Reference checks and IQ8R

* [Max Schaefer's end-to-end fixture](https://codeberg.org/maxexcloo/radiance/commit/040b5a3b451f7acd9b504167859571cbbdaaf3fa)
  supplies the synthetic checkpoint in `tests/tiny_model.h`, the independent float32
  transcription in `tests/gen/mknemochonkgolden.py` and its recorded predictions in
  `tests/nemochonk_golden.h`. Brilliance isolates the fixture in
  `engine_e2e_test nemochonk_checkpoint_and_containers_match_float32`. It compares
  the checkpoint, native container and IQ8R container with the same predictions.
  The short prompt fits entirely in the indexer's selection. The fixture has no MTP head.
* [1337Hero's nine-rule IQ8R recipe](https://codeberg.org/hazyumps/radiance/commit/c9f2acd7fce1d83198161883d2996a42c0083e6e)
  in `data/recipes/nemochonk-nano-iq8r.recipe` quantizes the trunk, including the indexer
  query and latent input projections, while retaining the packed MXFP4 experts.
  The test uses host conversion and checks all 13 matching matrices on its tiny model.

## File map and Windows changes

* `arch/mistrallarge5/` follows the architecture, chat format and text blocks.
  The native MTP head reuses sparse attention and the shortcut MoE. Encoder passes
  and image rows are refused. The optional GDP state_form parameter selects anchor
  replay so rejected proposals never become the committed recurrent state.
  Windows uses 64-bit strides and a separate scratch query in nano_r4d.
  The DLL claims its own ID. No stock architecture is shadowed.
* `libr4d/` builds `nano_r4d` from the new GDP, wide residual, activation,
  quantization and sparse attention units. The branch's padded DSA score row
  covers the head counts missing from the shared scorer. Existing multiples of
  16 through 64, index storage and selection stay in the shared library.
  The common row vocabulary comes from `abi/rad_op_schemas.h`. The ABI layout
  stays unchanged. Device checks use dedicated binaries.
* `libref/` and `libavx/` hold the GDP, sparse attention and residual sources.
  The host libraries register them alongside existing rows. Their elementwise
  units implement clamped squared ReLU. FP8 stores write scales directly to the
  cache so the reference and SIMD paths have no fixed 64-scale scratch limit.
* Shared `arch/common/rad_linear.h` and `rad_block_moe_q.h` carry the activation
  limit and optional rounding through the expert graph. Preserve Brilliance's
  external-norm gate geometry when updating.
* `core/format/checkpoint.*` recognizes Mistral consolidated shards and preserves
  the packed weight and scale planes. `core/text/tokenizer_json.cpp` adds Tekken
  digit grouping. The converter helper, reference encoder, roundtrip tool and chat
  checker are in `tools/`. Keep the template, golden vectors and regression tests
  with the corresponding upstream changes. Native conversion helpers stay in source.
* Windows packages include the plugin DLLs and text template. The
  [plugin status](../../docs/NEMOCHONK.md) describes the pending KTQ qualification.

On update compare against the above branch tip, review the two existing private
overlays' schema pins, then run the checkpoint, tokenizer, chat, reference,
architecture, GDP and sparse attention regressions on the Windows build.
Do not infer real-model qualification from generated fixtures.
