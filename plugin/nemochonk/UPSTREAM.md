# NemoChonk Nano and Flash plugin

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

## Shared kernels, 2026-12-24

Keep the stock sparse attention output quantizer in the reference and AVX
implementations for groups of 128 and 256. The Nano device row writes only
the main output and refuses fused requests. Keep the graph's separate quantizer.
The GDP kernels accept KTQ's `lower_bound` and Nano's `decay_lower_bound` with
the former taking precedence. The Nano graph still emits its original key.

## Shared Radiance sources, 2026-12-28

Use the stock wide residual implementations in libavx and libref. Nano, TP4-Lab and Mesh
also share the stock Mistral Large 5 chat format. Keep only differing overrides here.

## Native Nano vision, 2026-12-23

The Windows plugin uses [Radiance 2.13.0](https://codeberg.org/StillDeadcode/radiance/commit/fdf733d9307ee462d1ac270973b7b7c18fde8609)
under Apache-2.0 for the vision path. Keep the native BF16 and IQ8R claims, serial MTP
and `RAD_CHAIN_NONE`. The KTQ architecture has its own draft head and input contract.

* [Stock rad_block_vision.h](../../arch/mistrallarge5/rad_block_vision.h) supplies
  `PixtralNative` and `ImageRows` directly. The plugin's `mistrallarge5.cpp` follows stock's
  probe, declaration and encoder pass. Each 2 × 2 patch block makes one row. The tower starts
  at layer group `n_sub + 1` so that turning drafting off leaves its groups unchanged.
  A zero patch budget leaves the tower and both image scatters out of the graph.
* Both the trunk and `rad_block_ml5_mtp.h` scatter the rows of their own pass between
  embedding lookup and exact reduction. The shared MTP header defaults to no images
  for callers that do not declare a tower, including TP4-Lab.
* The 1337Hero Nano file at `a917529abc` names `radiance.encoder=vision` and contains
  186 plain BF16 vision weights, including groups 73 through 102. The builder reads
  the contiguous patch kernel as 2048 × 588. Tekken maps `[IMG]`, `[IMG_BREAK]` and
  `[IMG_END]` to 10, 12 and 13. These are directory and vocabulary checks only.
* `tests/mistrallarge5_vision_test.cpp` uses this plugin with the recording builder,
  the native image processor and the tiny tower fixture on libref. It covers the IQ8R
  draft history, zero patch budget, refusals and tower maps. The release checkpoint
  comparison remains opt-in. `tests/mistrallarge5_chat_test.cpp` checks the server's
  media markers in user messages and tool results alongside the existing text renders.

## Radiance 2.11.0, 2026-12-19

Radiance 2.11.0 brought NemoChonk into stock as `arch/mistrallarge5`, with its kernels and
references. This folder stays the Windows home, rebuilt against ABI 52. The stock arch is left out
of the build. Under `BRL_NEMOCHONK_PLUGIN` (set in `libr4d/CMakeLists.txt`), libref's `ref_gdp`,
`ref_sdsa` and libr4d's `r4d_gdp`, `r4d_attn_mqa_sparse_h256` and
`r4d_quant_pow2_e4m3` units stay out, and so do the libr4d rows of every op this plugin claims.
libr4d keeps stock's fused rows: `relu2_clamped_quant_fp8`, which stock's MoeQ declares for the
routed experts, and the fused IQ8R `had_quant_i8g` forms. At this revision only stock had Pixtral
vision. Before this folder is retired, the stock version needs Windows
qualification on Nano IQ8R, on Flash with logit-bias routing and on KTQ H385.

Stock's `tests/declare_matrix_test.cpp` follows this plugin where `nano_r4d` is built: its NemoChonk
cases load `nano_r4d` ahead of `libr4d`, model what `nemochonk-nano-iq8r-head.recipe` keeps in BF16
(the MTP head, `ffn_latent_out`, `ffn_down_shexp`),
run the head-MTP cases on one and two cards, and leave out the FP8-KV cases, which this
architecture refuses.

## Radiance 2.12.0, 2026-12-21

Stock 2.12.0 stores the streamed FP8-DS KV through `ref_kv_store_fp8ds`, with K and V as one
`[M, 1, head_dim]` row a token. `libref/ref_sdsa.cpp` here takes stock's `rows_of_n` case for that
shape, so the reference store serves it; `ref_test`'s streamed FP8-DS case checks it. The rest of
this folder is unchanged and is rebuilt against ABI 52.

## Draft head linears as stock stores them, 2026-12-20

Stock containers refused to draft here ([issue 48](https://github.com/adamczhang/Brilliance/issues/48)).
This plugin looked up eight of the MTP head's linears as `mtp.mtp.blk.N.*` (`attn_qkv`,
`attn_output`, `attn_idx_wq_b`, `attn_idx_wkw`, `ffn_latent_in`, `ffn_latent_out`, `ffn_up_shexp`,
`ffn_down_shexp`). Stock 2.11.0 stores `mtp.blk.N.*`.

* `arch/mistrallarge5/rad_ml5_linear.h` is Brilliance's own, after the KTQ plugin's helper of the
  same name. It takes stock's name first and the doubled one where the container holds only that,
  as the shipped Nano container does. Windows conversions now write stock's names. Earlier
  Brilliance releases cannot draft from such a file.
* The head's router: Radiance 2.13.0's shared MoE block takes `mtp.blk.N.glm_router.*`, and the doubled
  `mtp.mtp.blk.N.glm_router.*` where the container holds only that, as every file made before it does. This
  plugin follows, so a new conversion writes the first name and an earlier Brilliance cannot draft from it.
* No block was taken from stock for an int8 draft head. On an int8 trunk `ActQ::declare_qs`
  already gives the shared expert's product its int8 pair, and the down projection quantises its
  own input, so `ffn_down_shexp` may be IQ8R or BF16, in the head and in the trunk. Stock's
  `declare_pair` differs only in letting the producer write the codes.
* `tests/mistrallarge5_test.cpp` covers both spellings and a head with six IQ8R linears
  (`attn_idx_wkw` and `ffn_latent_out` BF16) on one and two ranks. `tests/declare_matrix_test.cpp`
  checks that layout's kernel rows. The stock-converted container from the issue (six IQ8R
  head linears) loaded on one card on 2026-12-20 with 7 draft tokens: drafts were accepted, and
  chat, a 9.3K-token prompt and a tool call answered correctly.
* Stock's own `nemochonk-nano-iq8r-head.recipe` also stores an int8 `ffn_latent_out` and
  `mtp.eh_proj`, and a two-bit `mtp.draft_head`. The Windows plugin reads the int8
  projections through LinearQ, using the projection's own group for the concatenated
  input. It scores drafts with the shared output weight. It does not use the optional
  two-bit reranker. The 1337Hero Nano at a917529abc exercised this path on two cards.
  Keep the BF16 projection path for earlier containers.

## One trunk scale group, refused by name, 2026-12-20

* `mistrallarge5.cpp` probes the first `gdp_out` after the trunk (`check_trunk_group`) and refuses a
  container whose int8 `gdp_out` keeps another scale group than the trunk. `GdpQ::declare` skips
  its own probe when `out.mapped` is set. The KV refusal names BF16 as the cache this plugin serves.
* This covers the Flash IQ3R-S recipe of Pearcenator/RadianceTP4-Lab: `gdp_out` and
  `ffn_latent_out` at 128 columns beside the 256-column trunk, and trellis-coded experts. That
  fork probes a group per linear (`gdp_o_g8`, `ln_g8`, `sff_g8`) and serves the experts with
  `moe_gemm_iqr`. None of that is taken here. Drop the refusal when it is.
* `tests/mistrallarge5_test.cpp` checks the refusal on one rank and on four.

## Nano indexer and optional int8 head, 2026-12-18

Windows port of the supplied [hazyumps/radiance update](https://codeberg.org/hazyumps/radiance/commit/8883f39bbb5f961594788899ed03bab6a591af1f)
from `7b321246` through `8883f39bbb5f961594788899ed03bab6a591af1f`.
Keep the Flash changes below when refreshing the Nano branch. This revision served text only
and set `RAD_CHAIN_NONE` with or without MTP. Upstream chained timings do not qualify this port.

* `dsa_token_score_fp8_h4` packs four heads per query and shares key tiles across
  queries only for a single sequence. Flash uses `dsa_token_score_fp8_padded` at eight heads.
* `dsa_token_select_nemo_i32` serves top 2048 at window zero for both. The planner supplies
  parameters alone. Reserve up to 64 rows of scratch at 256 chunks of 4096 tokens per row,
  even for a larger prefill band. At launch, split for at most 64 rows and 4 through 256
  chunks when the actual table fits the supplied aligned scratch. Otherwise use batched
  compaction. Strides and scratch arithmetic are 64-bit on Windows.
* Keep `nano_r4d` ahead of `libr4d` in the kernel list. The first matching plugin wins.
  The generic selector remains available in the shared DLL. The dedicated device test
  exercises both DLLs, including scratch limits, ties, multiple sequences and Flash.
* `data/recipes/nemochonk-nano-iq8r-head.recipe` adds one unrotated int8 `output.weight`
  rule to the nine trunk rules. Each row has one BF16 scale per 128 input columns.
  The embedding stays BF16. The trunk and serial draft share the same head, including
  the original BF16 head when present. Declaration tests cover one and two ranks.
  The recipe is optional and changes no preset.

This intake is a source review. Windows compilation, device comparisons and checkpoint
qualification remain pending.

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
  The native MTP head reuses sparse attention and the shortcut MoE. The vision path
  uses the stock header listed above. The optional GDP state_form parameter selects anchor
  replay so rejected proposals never become the committed recurrent state.
  Windows uses 64-bit strides and a separate scratch query in nano_r4d.
  The DLL claims its own ID. No stock architecture is shadowed.
* `libr4d/` builds `nano_r4d` from the new GDP, wide residual, activation,
  quantization and sparse attention units. The packed and padded DSA rows cover the head
  counts missing from the shared scorer. Existing multiples of 16 through 64,
  index storage and generic selection stay in the shared library.
  The common row vocabulary comes from `abi/rad_op_schemas.h`. The ABI layout
  stays unchanged. Device checks use dedicated binaries.
* `libref/` and `libavx/` hold the GDP and sparse attention overrides.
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
* Windows packages include the plugin DLLs and chat template. The
  [plugin status](../../docs/NEMOCHONK.md) describes the pending KTQ qualification.

On update compare against the Nano and Flash revisions above, review the two existing private
overlays' schema pins, then run the checkpoint, tokenizer, chat, reference,
architecture, GDP and sparse attention regressions on the Windows build.
Do not infer real-model qualification from generated fixtures.
