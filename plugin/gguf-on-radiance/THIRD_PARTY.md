# Third-party material

This repository is licensed under Apache-2.0 (`LICENSE`, `NOTICE`). Third-party files keep the
licences below.

Everything listed here was copied or adapted from **Radiance 2.9.0** (tag `v2.9.0`, commit
`acd90986`) and **2.10.0** (tag `v2.10.0`, commit `666dc202`; each section below says which) (<https://codeberg.org/StillDeadcode/radiance>, Apache-2.0, Copyright 2026 Deadcode and
the Radiance contributors), which itself carries code from **llama.cpp / ggml** (MIT, Copyright (c)
2023-2026 The ggml authors) and from **mikoskinen/r9700-exact-serving** (Apache-2.0, Copyright 2026
Mikael Koskinen). Nothing is taken from radiance-ktq or from any other project.

Texts kept in this repository:

| file | what it is |
|---|---|
| `LICENSE.llama-cpp` | the MIT licence text of llama.cpp / ggml |
| `NOTICE.radiance` | the parts of Radiance's NOTICE file that apply to what is copied here (Apache-2.0 section 4(d)); the full file is upstream |
| `plugins/q4g_kernels/LICENSE.radiance`, `plugins/qwen4exp_gguf/LICENSE.radiance`, `vendor/libquant/LICENSE.radiance` | the Apache-2.0 text, one beside each directory of copied code (identical files) |

## Files copied unchanged from Radiance 2.10.0

| here | Radiance path | notes |
|---|---|---|
| `plugins/qwen4exp_gguf/rad_qsa.h` | `arch/qwen4exp_fp8/rad_qsa.h` | |
| `plugins/q4g_kernels/r4d.h`, `r4d_args.h`, `r4d_common.h`, `r4d_emit.h`, `r4d_plugin.h` | `libr4d/` same names | |
| `plugins/q4g_kernels/r4d_ds41_elem.h`, `r4d_ds41_ggml.h`, `r4d_ds41_ggml.hip`, `r4d_ds41_ggml_layout.cpp`, `r4d_ds41_sparse.h`, `r4d_ds41_gg_mr_forms.h`, `r4d_ggml_wmma.hip` | `libr4d/` same names | block layouts and decoders follow llama.cpp's (MIT) |
| `plugins/q4g_kernels/r4d_ds41_ggml_mr.h`, `r4d_ds41_ggml_mr.hip`, `r4d_ds41_walk.h` | `libr4d/` same names | per Radiance's NOTICE, parts of these are ported from **mikoskinen/r9700-exact-serving** (Apache-2.0, Copyright 2026 Mikael Koskinen) |
| `plugins/q4g_kernels/r4d_q8.h`, `r4d_fwht.h` | `libr4d/` same names | the int8 and E4M3 row quantisers (and the rotation) that `q4g_hc.hip`'s up-mix writes with |
| `vendor/libquant/lq_ggml_planes.h`, `lq_ggml_port.h`, `lq_ggml_tables.cpp` | `libquant/` same names | llama.cpp / ggml code (MIT, notice in the files and in `LICENSE.llama-cpp`) |

## Files adapted from Radiance (2.10.0 for the headers; the .hip and layout files from 2.9.0) (changed; each carries a "MODIFIED" line at the top)

| here | Radiance path | what changed |
|---|---|---|
| `vendor/libquant/lq_ggml_planes.cpp` | `libquant/lq_ggml_planes.cpp` | pack functions for q4_K, iq4_xs, iq2_s and iq3_s, and the whole of Q2_0 (about 120 lines) |
| `plugins/qwen4exp_gguf/rad_block_ple.h` | `arch/qwen4exp_fp8/rad_block_ple.h` | `--ngram-table` tables in llama.cpp block types read as affine planes |
| `plugins/qwen4exp_gguf/rad_block_mtp_hc.h` | `arch/qwen4exp_fp8/rad_block_mtp_hc.h` | GGUF block types for the draft head's table and head; over a GGUF head, the draft candidates are rescored only when the plugin asks (`rerank_ggml`, `Q4G_DRAFT_RERANK`) |
| `plugins/qwen4exp_gguf/arch/rad_block_attn_gated_q.h` | `arch/common/rad_block_attn_gated_q.h` | joint [q\|gate] GEMM through a flat buffer plus copy |
| `plugins/qwen4exp_gguf/arch/rad_block_gdn_q.h` | `arch/common/rad_block_gdn_q.h` | split qkv / gate linears and the regrouped output order of a GGUF |
| `plugins/qwen4exp_gguf/arch/rad_block_moe_q.h` | `arch/common/rad_block_moe_q.h` | split shared-expert gate / up; `report_experts` |
| `plugins/q4g_kernels/r4d_chain.h` | `libr4d/r4d_chain.h` | `r4d_chain_wait_impl` empties the scalar data cache before it reads the record (matches upstream Radiance PR 1104); otherwise unchanged (says so in its header) |
| `plugins/q4g_kernels/q4g_layout.cpp` | `libr4d/r4d_ds41_ggml_layout.cpp` | includes, names, type list (says so in its header) |
| `plugins/q4g_kernels/q4g_kernels.hip`, with `q4g_gemv_body.inc` | `libr4d/r4d_ds41_ggml.hip` | cut-down copy: other block types and decoders. New: the int8 expert kernels (with `q4g_i8_body.inc`), the switch forms of the decode rows, the `logit_rerank` rows over q6_K and q8_0 heads and `q4g_ssm_regroup` (says so in its header) |
| `plugins/q4g_kernels/q4g_hc.hip` | `libr4d/r4d_hc_bf16.hip`, with a few helpers from `libr4d/r4d_gdn_wmma.h` and `r4d_gdn_args.h` | the bf16 decode path of `hc_read` and `hc_write_read` only (E4M3, tiled, prefill and G/S forms left out), `q4g_` names, and two new forms behind `Q4G_HC`: a preloaded prologue for bf16 and kernels A and B as one grid (says so in its header) |
| `plugins/q4g_kernels/q4g_wmma.hip`, with `q4g_wm_body.inc` | `libr4d/r4d_ds41_ggml.hip` (WMMA kernel) | kernel unchanged but for an odd slab count; the per-type decoders are new (says so in its header), and so are the step-schedule forms (`Q4G_WMMA_SGB`, in `q4g_wm_body.inc`) |

The lookup grids in `plugins/q4g_kernels/q4g_dev.h` (including the iq3_xxs grid used by the int8 kernels) are
llama.cpp / ggml tables (`ggml-common.h`, MIT, `LICENSE.llama-cpp`), as they are in Radiance's own copy.

The remaining files (`plugins/ggufimport/`, `plugins/q4g_kernels/q4g_*.h`, `q4g_plugin.cpp`,
`plugins/q4g_ref/`, `plugins/qwen4exp_gguf/qwen4exp_gguf.cpp`, `tools/`, `tests/`, `serve/`,
`sdk/`, `CMakeLists.txt`, `exports.map`) are original to this project, though they are written
against Radiance's plugin ABI and use its names, and the decoders follow llama.cpp's formulas.
`sdk/Containerfile` does not copy Radiance files: it copies the published runtime image's
`/opt/radiance` prefix at build time.

## Used at run time, not included

| thing | source | licence | note |
|---|---|---|---|
| Radiance 2.10.1 runtime image | `docker.io/stilldeadcode/radiance:2.10.1` | Apache-2.0 (plus its own third-party notices) | pulled, not bundled |
| ROCm dev image | `docker.io/rocm/dev-ubuntu-24.04:10.1.0-full` | various (AMD ROCm, Ubuntu) | pulled at build |
| llama.cpp `libggml-base.so` | llama.cpp release builds, tested with b12738 | MIT | reference decoder for the checks; you supply it |
| Qwen3.8-Flash-Next GSQ-RCO Coder GGUF | <https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF> | the card says **Apache-2.0**; its base model `Qwen/Qwen3.8-Flash-Next` is under the **Qwen Community License 1.0** | link only. The two do not obviously agree: read both cards before redistributing anything derived from the weights, including a converted `.rad` |
| MTP draft head | `StillDeadcode/qwen3.8-next-flash-iqr-v4` (<https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4>) | **Qwen Community License 1.0** (`license: other`) | link only. Its condition on Model-as-a-Service / AI-work-assistant businesses applies to the head and to any `.rad` that contains it. A `.rad` converted from either model must not be published from here |
| DFlash2 drafter (optional, measured only) | `nazeshinjite/Qwen3.8-Flash-Next-DFlash2-GGUF` (<https://huggingface.co/nazeshinjite/Qwen3.8-Flash-Next-DFlash2-GGUF>), a quantisation of `incoai/Qwen3.8-Flash-Next-DFlash2` | the card says **Apache-2.0** | link only; `tools/dflash_gguf.py` converts it locally |
| `numpy` | PyPI | BSD-3-Clause | used by `tests/kld.py`; installed by you |

## Model files

This repository ships no weights. You download the GGUF (and, optionally, the MTP head) yourself and
convert locally with `tools/convert.sh`; that is the intended use. The licences of those files still
apply to you: read both cards, and do not publish a converted `.rad` without checking them.

## Not in this repository, and not for republishing from it

- Model weights, converted `.rad` containers (they embed the GGUF's blocks and the MTP head), and
  any extract of the drafter container. None is in this repository.
- Radiance itself and its container image.
