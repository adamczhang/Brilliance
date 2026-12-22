<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright 2026 keptn42 -->
# `libr4d_museglimmer`

RDNA 4 (`gfx1201`) out-of-tree delta kernel library for Meta Muse Glimmer 1.0 and 1.5 dense KTQ
models and DFlash-2 (Radiance ABI 52).

## Exported Kernels

Every kernel exports level-2 ABI kernel chaining (`r4dchain_` wrappers) and builds with
`-ffp-contract=off` for bit-exact parity against unfused stock Radiance kernels. The library
registers 14 schemas and 34 chained kernels (30 base kernels plus 4 `_host` non-P2P twins):

1. `muse_rope_table`: computes `[M, 128]` f32 NeoX RoPE `[cos_0..63, sin_0..63]` once per step
   (with optional YaRN) for sharing across all sliding layers.
2. `muse_qk_norm_rope_kv`: wave-packed (1 WG per token row, 8 waves, 1 wave per head) weightless
   Q/K RMSNorm (`q_mult=3.87`, `eps=1e-5`), optional sliding NeoX RoPE (using `cos_sin` table or
   `positions`), and paged KV cache store (`bf16`, `i8`, or `f8e4m3`).
3. `muse_sigmoid_mul`: vectorized `sigmoid(gate) * attn_out` in BF16 when fused attention gating is
   inactive.
4. `muse_post_norm_add`: register-staged 128-bit centered post-RMSNorm (`post_eps=1e-8`,
   `wadd=1.0`) and residual add (`b_x += post`).
5. `muse_sandwich_norm`: register-staged 128-bit post-RMSNorm (`1e-8`), residual add, and next
   pre-RMSNorm (`1e-5`) in one launch (`3 -> 1`, `h_out` may alias `branch`).
6. `muse_attn_paged_gate` (4 rows: `gqa=16/8`, `bf16`/`i8` KV): chained split-KV paged causal
   attention (`q_len <= 32`) fused with the BF16 sigmoid output gate.
7. `muse_attn_paged_gate_tree` (4 rows: `gqa=16/8`, `bf16`/`i8` KV): chained split-KV tree verify
   attention (`q_len <= 64`, `spec_parent` ancestor mask) fused with the BF16 sigmoid output gate.
8. `attn_paged_qrow_tree` (4 rows: `gqa=16/8`, `bf16`/`i8` KV, stock ABI 52 schema, priority 75):
   chained split-KV tree verify attention (`q_len <= 64`) without output gating.
9. `attn_paged` (6 rows: `gqa=16` split into `window=0` and `window >= 1` at priority 75, plus
   `gqa=8` at priority 65; `q_len <= 32`, `bf16`/`i8` KV, stock ABI 52 schema): chained split-KV +
   WMMA decode/verify fallback when `aq_o` disables fused attention gating.
10. `logit_softcap` (`f32`): chained float4 vectorized `cap * tanh(x / cap)`.
11. `muse_logits_gemm_softcap` (`bf16`, `M <= 64`): single-pass chained WMMA BF16 `lm_head` fused
    with in-register `f32` logit softcap.
12. `logit_rerank` (plain BF16 head only, `R <= 32`): chained vectorized BF16 DFlash-2 candidate
    rescoring with exact lower-global-id tie-breaking.
13. `muse_ar_post_norm_add` (TP2 and TP4, P2P + `_host`): chained collective all-reduce (TP2 exact
    BF16 / WHT6 wire; TP4 one-shot / per-row two-shot) fused with centered post-RMSNorm and
    residual add (`M <= 128`).
14. `muse_ar_sandwich_norm` (TP2 and TP4, P2P + `_host`): chained collective all-reduce fused with
    centered post-RMSNorm, residual add, and next pre-RMSNorm (`4 -> 1`, `M <= 128`).

## Usage

`museglimmer_ktq` detects `libr4d_museglimmer` when present in `RADIANCE_HOME`. If
`libr4d_museglimmer.so` is absent, `museglimmer_ktq` falls back to stock Radiance ops (including
chained `act_mul` with `act="sigmoid"`) plus `ktqi` sandwich and `sigmoid_mul` fusions.

Note: `libr4d_museglimmer` registers chained stock-schema overrides for `attn_paged` (`head_dim=128`,
`gqa=16` split by `window=0` and `window >= 1` at priority 75, and `gqa=8` at priority 65),
`attn_paged_qrow_tree` (`head_dim=128, gqa=16/8, q_len <= 64`), `logit_softcap`, and plain-BF16
`logit_rerank`. Validate cross-model parity whenever serving other models from the same
`RADIANCE_HOME`.
