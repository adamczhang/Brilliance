<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright 2026 keptn42 -->
# `libr4d_museglimmer`

RDNA 4 (`gfx1201`) out-of-tree delta kernel library for Meta Muse Glimmer 1.0 and 1.5 dense KTQ
models (Radiance ABI 51).

## Exported Kernels

Every kernel exports level-2 ABI kernel chaining (`r4dchain_` wrappers) and builds with
`-ffp-contract=off` for bit-exact parity against unfused stock Radiance kernels:

1. `muse_qk_norm_rope_kv`: fuses weightless Q/K RMSNorm (`q_mult=3.87`, `eps=1e-5`), optional
   sliding NeoX RoPE (with YaRN support), and paged KV cache store (`bf16`, `i8`, or `f8e4m3`)
   into one launch per layer (`-182` launches/step on Muse Glimmer 1.5 30B).
2. `muse_sigmoid_mul`: fuses `sigmoid(gate) * attn_out` in BF16 for decode/verify bands where
   `ktqi_actq` (`sigmoid_mul`) is inactive (`T=2..16`).
3. `muse_post_norm_add`: fuses centered post-RMSNorm (`post_eps=1e-8`, `wadd=1.0`) and residual
   add (`b_x += post`).
4. `muse_sandwich_norm`: fuses post-RMSNorm (`1e-8`), residual add, and next pre-RMSNorm (`1e-5`)
   into one launch (`3 -> 1`) at `T=2..16` on TP1.
5. `muse_ar_post_norm_add`: chained TP2 collective all-reduce (lossless exact BF16 or rotated
   WHT6 6-bit wire) fused with centered post-RMSNorm and residual add (`M <= 64`).
6. `muse_ar_sandwich_norm`: chained TP2 collective all-reduce (exact BF16 or WHT6 wire) fused
   with centered post-RMSNorm, residual add, and next pre-RMSNorm (`4 -> 1`, `M <= 64`).

## Usage

`museglimmer_ktq` detects `libr4d_museglimmer` automatically when present in `RADIANCE_HOME`.
If `libr4d_museglimmer.so` is absent, `museglimmer_ktq` falls back cleanly to stock Radiance
ops plus `ktqi` sandwich and `sigmoid_mul` fusions.
