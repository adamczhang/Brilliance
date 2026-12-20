# Relic-Y2K-20B-Chat (ChatY2K)

[General Reasoning checkpoint and configuration](https://huggingface.co/GeneralReasoning/Relic-Y2K-20B-Chat/tree/cbaa70b4916569483293b65ea74b383b87b7364f)
at revision `cbaa70b4916569483293b65ea74b383b87b7364f`. The model is licensed
under Apache 2.0. Its NOTICE credits Copyright 2026 General Reasoning.

Brilliance ported this architecture first (Windows port and recipe from commit `20ade28cb`).
Radiance v2.11.0 (`127f1647`) took the port into upstream: its `arch/relicy2k/` and
`data/recipes/relic-y2k-20b-iq8r-v4.recipe` are byte-identical to Brilliance's copies, so the
v2.11.0 merge removed `plugin/relicy2k/arch/` and builds the stock architecture from the arch
glob. This folder now keeps only this record. The model repository supplies the configuration,
tokenizer and weights. Brilliance distributes the plugin and recipe without weights.

- `arch/relicy2k/` (stock since Radiance v2.11.0) builds the architecture DLL against the Radiance
  plugin SDK.
  The text path shares AttnQ and MlpQ. Every fifth layer has full attention with
  RoPE base 1,000,000. The other layers retain 1,024 tokens with base 10,000.
- `core/format/checkpoint.cpp` dispatches the exact combination of `qwen3`
  and `Y2kSwaForCausalLM` before Qwen3 retrieval model handling.
- `data/recipes/relic-y2k-20b-iq8r-v4.recipe` requires RADGRAM2 calibration
  inputs. It preserves BF16 embeddings and uses a separate unrotated output head.
- `arch/CMakeLists.txt`'s glob builds the stock architecture, and `win/cmake/package.tsv`
  packages `relicy2k.dll`. The single-card profile uses the embedded chat template.
- `tests/relicy2k_test.cpp` (upstream's since v2.11.0, with a per-layer window test) and
  `tests/checkpoint_test.cpp` check layer routing,
  encoding, whole scale groups and dispatch. Recheck the layer pattern, both RoPE
  bases, tokenizer and tensor layout when the model changes.
