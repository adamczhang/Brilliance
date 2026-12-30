<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright 2026 keptn42 -->
# `libr4d_museglimmer`

RDNA 4 (`gfx1201`) out-of-tree delta kernel library for Meta Muse Glimmer 1.0, Meta Muse Glimmer 1.5, and DFlash-2 (Plugin ABI 53, Radiance `v2.13.0`).

## Exported Kernels

Every kernel exports level-2 ABI kernel chaining (`r4dchain_` wrappers) and builds with `-ffp-contract=off` for bit-exact parity against stock Radiance kernels. The library registers 18 schemas and 55 chained kernels (49 base kernels plus 6 `_host` non-P2P twins):

1. `muse_rope_table`: Computes `[M, 128]` f32 NeoX RoPE `[cos_0..63, sin_0..63]` once per step (with optional YaRN) for sliding layers.
2. `muse_qk_norm_rope_kv`: Runs wave-packed weightless Q/K RMSNorm (`q_mult=3.87`, `eps=1e-5`), optional NeoX RoPE, and paged KV cache store (`bf16`, `i8`, or `f8e4m3`).
3. `muse_sigmoid_mul`: Computes vectorized `sigmoid(gate) * attn_out` in BF16 when fused attention gating is inactive.
4. `muse_post_norm_add`: Runs register-staged 128-bit centered post-RMSNorm (`post_eps=1e-8`, `wadd=1.0`) and residual add (`x += post`).
5. `muse_sandwich_norm`: Fuses centered post-RMSNorm (`1e-8`), residual add, and next pre-RMSNorm (`1e-5`) in one launch (`h_out` may alias `branch`).
6. `muse_sandwich_norm_rot`: Fuses centered post-RMSNorm, residual add, next pre-RMSNorm, and multi-plane `suh` FWHT128 rotation into `aq_f16` (with optional `h_out`).
7. `muse_attn_paged_gate` (4 rows: `gqa=16/8`, `bf16`/`i8` KV): Runs chained split-KV paged causal attention (`q_len <= 32`) with a fused BF16 sigmoid output gate.
8. `muse_attn_paged_gate_rot` (4 rows: `gqa=16/8`, `bf16`/`i8` KV): Runs `muse_attn_paged_gate` fused with `suh` FWHT128 rotation into `aq_f16`.
9. `muse_attn_paged_gate_tree` (4 rows: `gqa=16/8`, `bf16`/`i8` KV): Runs chained split-KV tree-verify attention (`q_len <= 64`, `spec_parent` mask) with a fused BF16 sigmoid output gate.
10. `muse_attn_paged_gate_tree_rot` (4 rows: `gqa=16/8`, `bf16`/`i8` KV): Runs `muse_attn_paged_gate_tree` fused with `suh` FWHT128 rotation into `aq_f16`.
11. `attn_paged_qrow_tree` (4 rows: `gqa=16/8`, `bf16`/`i8` KV, stock ABI 53 schema, priority 75): Runs chained split-KV tree-verify attention (`q_len <= 64`) without output gating.
12. `attn_paged` (14 rows, `q_len <= 32`, `bf16`/`i8` KV, stock ABI 53 schema): Runs chained split-KV and WMMA attention across three modes:
    - `causal=1, window=0`: `gqa=16` (`q_len 17..32`) and `gqa=8` (`q_len 17..32`) at priority 65.
    - `causal=1, window >= 1`: `gqa=16` and `gqa=8` (`q_len 1..32`) at priority 75.
    - `causal=0` (DFlash-2 bidirectional): `gqa=16` and `gqa=4` at priority 75, plus `gqa=8` at priority 65 (`q_len 1..32`).
13. `logit_softcap` (`f32`): Computes chained float4 vectorized `cap * tanh(x / cap)`.
14. `muse_logits_gemm_softcap` (`bf16`, `M <= 64`): Fuses single-pass WMMA BF16 `lm_head` with in-register `f32` logit softcapping.
15. `logit_rerank` (plain BF16 head only, `R <= 32`): Runs chained vectorized BF16 DFlash-2 candidate rescoring with lower-global-id tie-breaking.
16. `muse_ar_post_norm_add` (TP2 and TP4, P2P + `_host`): Fuses collective all-reduce (`M <= 128`) with centered post-RMSNorm and residual add.
17. `muse_ar_sandwich_norm` (TP2 and TP4, P2P + `_host`): Fuses collective all-reduce (`M <= 128`) with centered post-RMSNorm, residual add, and next pre-RMSNorm.
18. `muse_ar_sandwich_norm_rot` (TP2 and TP4, P2P + `_host`): Fuses collective all-reduce (`M <= 128`) with sandwich norm and multi-plane `suh` FWHT128 rotation into `aq_f16` (with optional `h_out`).

## Usage

`museglimmer_ktq` detects and wires `libr4d_museglimmer.so` when present in `RADIANCE_HOME`. If `libr4d_museglimmer.so` is absent, `museglimmer_ktq` falls back to stock Radiance ops (including chained `act_mul` with `act="sigmoid"`) plus `ktqi` sandwich and `sigmoid_mul` fusions.

Because `libr4d_museglimmer` registers chained stock-schema overrides for `attn_paged`, `attn_paged_qrow_tree`, `logit_softcap`, and plain-BF16 `logit_rerank`, validate cross-model parity before sharing one `RADIANCE_HOME` across architectures.

## See Also

- [Build Guide](../../docs/BUILD.md) | [Environment](../../docs/ENVIRONMENT.md) | [museglimmer_ktq](../museglimmer_ktq/README.md)
