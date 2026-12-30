# Supported Architectures

Radiance loads architecture `.so` plugins from `$RADIANCE_HOME/architectures/` (current ABI: **53**). Every plugin is selected by `(arch_id, quant_descriptor)` from the container or checkpoint metadata.

Common rule: legacy 1.x block-FP8, MXFP4 trunk, M2XFP4 and ParoQuant containers are refused at startup (`linear_retired` in `arch/common/rad_linear.h`). Serve BF16, IQ8R, IQR-V4, EXL3-V3, W4A8 or GGUF containers instead.

---

## Text & Multimodal LLMs

| Plugin | Arch ID(s) | Models & Highlights |
|---|---|---|
| `arch/qwen35_bf16`, `qwen35_fp8` | `qwen35`, `qwen35moe` | Qwen3.5 / 3.8 dense (27B etc.) & Qwen3.5 / 3.6 MoE (35B-A3B), hybrid GDN + full attention, M-RoPE vision/video, DFlash2 / MTP drafter, control vectors, Matilda Quokka 1 (`quokka`: an f32 relay between two layers), Prism's Ternary Bonsai 2 and 2.5 at two bits from their GGUFs (`w2a8_hadamard`, one card) (`qwen35_fp8` claims `fp8_e4m3`, `w8a8_fwht128` and `w2a8_hadamard`); llama.cpp `qwen35` GGUFs of the dense models via `rad-convert` (see [`TOOLS.md`](TOOLS.md#rad-convert)) |
| `arch/qwen4exp_fp8` | `qwen4exp`, `qwen4_moe` | Qwen3.8-Flash-Next MoE and Qwen4-35B-A3B (the same architecture at hidden 2048, 40 layers, 256 experts; `model_type: qwen4_moe` maps to `qwen4exp`; QSA on 4-token pages at 4, 6, 8 and 12 queries a KV head, so any of TP1/2/4; see [`docs/QWEN4-35B.md`](QWEN4-35B.md)), QSA sparse attention ([`docs/QSA.md`](QSA.md)), IQR-V4 / W4-W6 / int8 / GGUF experts, PLE n-gram table, vision, DFlash2 / MTP drafter |
| `qwen35_exl3` (out-of-tree) | `qwen35`, `qwen35moe` (`exl3i`) | Qwen3.5 dense & MoE with EXL3-V3 trellis linears (`mad` codebook, `exl3i`, RDNA4), MTP, vision |
| `arch/qwen3vl` | `qwen3vl` | Qwen3-VL dense (e.g. 32B W4A8) with DeepStack vision features & M-RoPE |
| `arch/gemma3` | `gemma3` | Gemma 3 & TranslateGemma 27B (BF16 / IQ8R / W4A8, DFlash2); llama.cpp `gemma3` GGUFs via `rad-convert` (see [`TOOLS.md`](TOOLS.md#rad-convert)) |
| `arch/gemma4`, `gemma4_bf16` | `gemma4` | Gemma 4 dense (12B/31B) & MoE (26B-A4B), sliding-window + global KV, vision, E2B/E4B audio, IQR/IQ8R-V4, DFlash2 / MTP, control vectors |
| `gemma4_exl3` (out-of-tree) | `gemma4` (`exl3i`) | Gemma 4 dense & MoE with EXL3-V3 trellis linears (`exl3i`, RDNA4), vision/audio, assistant/DFlash drafter |
| `arch/glm5next` | `glm5next` | GLM-5.3-Flash, MLA with int8 or rotated int6 (i6r) latent cache (`plugin/glm`), f16 KDA state, 4 mHC residual streams, vision, native serial MTP |
| `arch/deepseek41` | `deepseek41` | DeepSeek-V4.1-Flash, MLA + sparse sink attention, GGUF / tiered experts, vision, DSpark drafter, GLP control vectors (refused beside DSpark unless `num-speculative-tokens: 0`) |
| `arch/ernie55` | `ernie55` | Baidu ERNIE-5.5-Flash-Preview, IQ8R / block-FP8 trunk, MXFP4 or IQR-V4 experts, bf16 or i8 DSA latent cache, TP3 EP, DSpark drafter |
| `arch/gptoss` | `gptoss` | OpenAI GPT-OSS 20B (24L/32E) & 120B (36L/128E), alternating 128-window & full sink GQA 64/8 (`head_dim` 64), YaRN 131K, Harmony reasoning & tools, IQ8R trunk + IQR-V4 experts, TP 1/2/4/8 |
| `arch/bailing_hybrid*` | `bailing_hybrid` | Ling-3.0-flash / tiny (IQ8R + 5 GGUF variants: `iq4_nl`, `q4_K_M`, `q5_K_M`, `q6_K`, `q8_0`), MLA paged prefill |
| `arch/mistrallarge5` | `mistrallarge5` | Mistral NemoChonk-Nano-95B-A7B-Preview (native `params.json` release): gated DeltaProduct linear attention (3 Householder steps) + DSA-indexed sparse MQA (1 KV head of 256), shortcut latent MoE (512 experts, top-10, 1 shared), 3-stream wide residual; BF16 trunk as stored + MXFP4 experts copied bit-exact, TP 1/2/4, optional FP8 core KV. Pixtral vision tower and MTP drafter (served; see below). NemoChonk-Flash's variant switches are refused by name. Tekken v15 via `tools/tekken_to_hf.py`, `[THINK]` reasoning, `[TOOL_CALLS]` tools, `reasoning_effort` low / high / max (see below) |
| `arch/nemotronh` | `nemotronh` | NVIDIA Nemotron-3.5-Bolt-74B-A9B hybrid Mamba/attention/MoE, IQ2_XXS/IQ8R, LiliCorr drafter; Nemotron-Labs-Cascade-3-30B-A3B (plain relu² MoE at model width, NoPE attention, no drafter), IQ6R |
| `plugin/nemotronnano` | `nemotronnano` | Nemotron-Labs-Cascade-3-30B-A3B containers that name this architecture (freqmodn's IQ4R-V4), one card |
| `arch/flint` | `flint` | Recursive Flint 39.8B-A2.5B, sink attention + 513 sliding window, IQ8R, DFlash2 drafter |
| `arch/inkling2` | `inkling2` | Inkling 2 Mini loop backbone, relative attention (`RADIANCE_REL_COMPACT_MIN`), vision, DFlash2, `hc=1` control vector |
| `arch/museglimmer`, `museglimmer_ct` | `museglimmer` | Meta Muse Glimmer 30B and 1.5 30B (BF16, W4A8, IQ8R, IQR-V4), windowed ViT + video, DFlash2 |
| `arch/llama_fp8`, `llama_dense_fp8` | `llama`, `mistral`, `nanbeige` | LLaMA-family, MiniCPM5-2B, Mistral 7B (a `sliding_window` shorter than the context is refused), Nanbeige 4.3 33B & 3B (looped `num_loops=2`, BF16, IQ8R, DSpark / DFlash2 drafters) |
| `arch/minicpm5moe` | `minicpm5moe` | MiniCPM5-15B-A2.5B MoE (dense L0, 160-expert top-16 MoE + ungated shared expert L1–27, gated Q attention, BF16 / IQ8R / W4NL64, DSpark drafter) |
| `arch/relicy2k` | `relicy2k` | Relic-Y2K-20B-Chat, sliding and full attention with distinct RoPE bases, BF16 or IQ8R-V4 |
| `arch/laguna` | `laguna` | Poolside Laguna S 2.1 (118B-A8B): 48 hybrid global/SWA layers, per-head softplus gates, sigmoid top-10 over 256 experts plus a shared expert. BF16 with a GPTQ-calibrated IQR-V4 expert recipe and a DFlash drafter |
| `arch/spark25_bf16`, `spark25_w8a8` | `spark25` | Spark X2.6 4B (BF16, IQ8R, thinking + tool calls, DSpark drafter, TP 1/2/3/4/8) |
| `arch/lfm2_bf16`, `lfm3_bf16` | `lfm2`, `lfm3` | LiquidAI LFM2 / LFM2-VL and LFM3-1.7B (BF16 / IQ8R) |
| `arch/hyv3` | `hyv3` | Tencent Hy-Memory-30B-A3B (BF16, W4 GPTQ, GGUF) |
| `arch/hyv4flash` (Brilliance) | `hyv4flash` | Tencent Hy4-flash from its bf16 checkpoint: TP1/2/4 text trunk, Engram, pictures and video, quantised experts and trunk by recipe ([`docs/HY4FLASH-QUANT.md`](HY4FLASH-QUANT.md)), DFly2 drafter ([the section below](#hyv4flash-tencent-hy4-flash)) |
| `arch/raon1mini` | `raon1mini` | KRAFTON Raon-1 mini 30B-A4B sparse MoE (BF16 / MXFP8 import, DFlash2 drafter) |
| `arch/unlimitedocr_bf16` | `unlimitedocr` | Baidu Unlimited-OCR with DeepEncoder vision tower |
| `arch/clef`, `arch/laya` | `clef`, `laya` | Decision / SystemOne models (`/v1/systemone`, `/v1/decisions`); hs-decide-1-flash too, served by the `qwen35` plugins with `--set decision.type=hsdecide` |
| `arch/d1set` | `d1set` | LiquidAI d1-2B (`d1_attention: set`) on the LFM3 trunk (BF16 / IQ8R): the state and up to 16 questions in one pooled pass, the full-attention layers reading d1's set mask (`attn_cross` over gathered keys); noul, choice (and `multiple`), score and number estimates on `/v1/systemone` with the release's calibration. Span reads (text / number / date without a range), boxes and media are refused by name |
| `arch/readout_bf16`, `readout_w8a8` | `readout` | 255-code readout decision models on the Qwen3.5 / 3.8 trunk (BF16 / IQ8R, TP1 or TP2): full attention over the whole prompt, recurrent depth, one prompt a question on the pooled path (templates below) |
| `arch/decider` | `decider` | roudone Decider-4B (JEV pointer head on the Qwen3.5 text trunk, BF16 / IQ8R, TP1): one causal row a question, the head's q/k projections read off the logits row (see below) |

### Decider (JEV pointer head)

[roudone/Decider-4B](https://huggingface.co/roudone/Decider-4B) ships a bare `Qwen3_5TextModel` backbone and a
`pointer_head.safetensors` (q/k Linear 2560 to 256, with bias). Re-key the backbone to `model.language_model.*` with
`model_type qwen3_5`, rename the head to `decider_head.{q,k}.weight` (bf16), and pass its biases and the manifest's
temperature as metadata:

```sh
rad-convert backbone-hf -o decider-iq8r.rad --arch decider --add decider_head.safetensors \
  --set decision.type=decider --set decision.decider.temperature=1.0 \
  --set "decision.decider.q_bias=<256 floats>" --set "decision.decider.k_bias=<256 floats>" \
  --recipe decider-iq8r.recipe \
  --set quantization_config.quant_method=w8a8 --set quantization_config.fmt=fwht128
```

`decider-iq8r.recipe` is the `blk.*` lines of `data/recipes/qwen35-readout-iq8r.recipe`.
`/v1/systemone` takes the release's own request and answer form (`core/server/adapters/decider.cpp` ports its
`schema.py` / `model.py` / `server.py`: render, the `<|name|>` escape, limits, 422s); `/healthz` is served for its
clients. Each question is one row (`<|fim_prefix|>` state `<|fim_middle|>` instructions, then
`<|box_start|>` option `<|box_end|>` each, `<|fim_suffix|>`); the first runs alone so the rest reuse the state from the
prefix cache. The plugin keeps final-norm rows in its own paged group and writes `Wq h[decide]` and `Wk h[option_j]`
(f32, 256 columns each) into the logits row as scored candidates (hence the 65536 cap); the server adds the biases and
takes the dot products and softmax in double. Measured on one R9700 against the release's vLLM server, same requests:
4.4x to 7.7x the throughput; against HF transformers, IQ8R flips 23 of 735 verdicts (bf16 18, vLLM 15).
A converted container: [NeuralNotwerk/Decider-4B-Radiance-IQ8R](https://huggingface.co/NeuralNotwerk/Decider-4B-Radiance-IQ8R).

### Decision readout templates

d1-2B: the language model as a plain `lfm3` checkpoint (`model.language_model.*` as `model.*`, `text_config` flattened), then `rad-convert <that> --arch d1set --set decision.type=d1set --set decision.d1set.calibration=<calibration.json> --set decision.d1set.specials=<the added special tokens, a JSON list> --set decision.d1set.codes=2 --set decision.d1set.numbers=1 --set decision.d1set.set_size=16` (IQ8R: add `--recipe data/recipes/lfm3-1.7b-iq8r.recipe`). The prompt strings are the release's, under the LFM Open License v1.0 (`core/server/adapters/LICENSE.lfm`).
d1set's two ops beyond the LFM trunk, `attn_cross` (the set mask) and `lora_expand` (the answer slots' dot products), come from libr4d, libhalo or libcdna where those load, and from libgeneric's `attn_cross_bf16` / `lora_expand_scalar` on every other AMD GPU (libv20 on `gfx906`, libr2d on `gfx103x`, libr3d on `gfx110x`). Those rows have been checked on `gfx1201` with libgeneric loaded ahead of libr4d; Vega 20, RDNA2 and RDNA3 themselves are untested.

`rad-convert <release> --arch readout --set decision.type=readout` (IQ8R: add `--recipe data/recipes/qwen35-readout-iq8r.recipe --set quantization_config.quant_method=w8a8 --set quantization_config.fmt=fwht128`) reads `decision_config.json` and adds `readout.safetensors`. `decision.readout.template` picks the release's prompt and answer form (`core/server/adapters/readout_<template>.cpp`): set from GLiDE's `prompt_format` and d3's `format_id` (`d3-code-readout-v1`), else given with `--set decision.readout.template=<template>`.

A readout container's `layer_types` is read as its layer schedule as written, so releases whose full-attention layers do not follow `full_attention_interval` (such as d3-edge) are served. Non-readout Qwen3.5 containers keep the interval check.

| Template | Releases |
|---|---|
| `meteor` | chiranko PKU-KCL-Meteor-v1.5-0.8B / 2B / 4B / 9B / 27B (f32 readout, text only) |
| `d3` | vLLM-SR Decision 3.0 (d3-edge / d3-mini, f32 readout, text only; `format_id` `d3-code-readout-v1`) |
| `glide` | fastino GLiDE-0.8B / 2B; pictures as image parts of the state (27B ships the tower) |
| `adjudex` | newsbang Adjudex (4B v7, 9B v5, 27B v5), up to four pictures in `images`; 0.8B v7 (`attention_mode: block_bidirectional`) is refused at convert |
| `glide` | fastino GLiDE-9B / 27B, with the `midloop` recurrent depth |
| `pplx` | perplexity-ai pplx-decider-flash-v1.3 and pplx-decider-v1.3 (27B) (joint_config protocol 4, separate layout, pictures in `images`; Locate not served; v1.2's protocol 3, every question inline in one sequence, is not) |

## Image, Video, Audio & 3D Generation

| Plugin | API | Models & Highlights |
|---|---|---|
| `arch/qwenimage21` | `/v1/images/*` | Qwen-Image 2.1 & 2.1-Turbo (IQ8R, text-to-image and up to 10-ref edits, 2048x2048 default) |
| `arch/qwenimageeditplus` | `/v1/images/edits` | Qwen-Image-Edit-2511 (multi-image instruction editing, Qwen2.5-VL ViT encoder, `flow_euler` renorm) |
| `arch/mossimage` | `/v1/images/*` | MOSS-Image (prompt-to-image, FLUX.2 VAE decoder, BF16 / IQ8R / LoRA; reference edits for an edit adapter with `plugin-options: {mossimage: {references: prefix-t0}}` and `edit-lora`, about 2.5 GiB of VRAM per reference at tp 1) |
| `arch/krea2` | `/v1/images/*` | Krea 2 Raw & Turbo (IQ8R, text-to-image, instruction editing, registered outfill) |
| `arch/flux2` | `/v1/images/*` | FLUX.2 [klein] 4B & 9B, base, distilled & finetunes (BF16 / IQ8R / LoRA, text-to-image and up to 10-ref edits) |
| `arch/flux3` | `/v1/images/*` | FLUX.3 [klein] base & distilled (IQ8R, text-to-image and up to 10-ref edits) |
| `arch/ideogram46` | `/v1/images/*` | Ideogram 4.6 [dev] (BF16 / IQ8R, text-to-image and up to 4-ref edits, logit-normal 12-step schedule, 2048x2048 default) |
| `arch/sdxl` | `/v1/images/*` | Stable Diffusion XL & single-file finetunes (Illustrious, NoobAI, Pony) |
| `arch/anima` | `/v1/images/*` | Anima (BF16) |
| `arch/zimage` | `/v1/images/*` | Z-Image-Turbo & Z-Image (BF16 / IQ8R / LoRA, text-to-image, FLUX.1 VAE decoder, 8-step Turbo default) |
| `arch/esrgan`, `realplksr`, `dat`, `kandinskyimagesr` | `/v1/images/edits` | Image filter upscalers: ESRGAN, RealPLKSR, DAT (BF16) and Kandinsky ImageSR 2.0 & 2.0 Flash (BF16 / IQ8R, multi-scale & creativity levels) |
| `arch/u2net` | `/v1/images/mask` | U^2-Net and IS-Net subject masks: u2netp, u2net, isnet-general-use and their retrainings (BF16; 320x320, IS-Net 1024x1024) |
| `arch/ben2` | `/v1/images/mask` | BEN2 Base subject mattes, hair and fine edges kept (BF16; 1024x1024, 512x512 with `--set ben2.side=512`) |
| `arch/seedvr2` | `/v1/images/edits`, `/v1/videos` | SeedVR2 3B & 7B one-step restoration of pictures and clips (BF16 / block FP8) |
| `arch/minimaxh3` | `/v1/videos`, `/v1/images/*` | MiniMax-H3 & FastH3 (int8/W4A8 DiT, stereo audio, optional 2x latent upscaler, ComfyUI node in `integrations/`); Sol VAE decoder (`vae.sol_decoder`, 24 blocks, 5-latent blocks whole, `sol_*` ops in libavx/libgeneric/libref); MiniMax-H3-Image (int8, text-to-image and up to 16-ref edits, distilled 6-step schedule, 2048x2048 default) |
| `arch/kandinsky6sr` | `/v1/images/edits`, `/v1/videos` | Kandinsky 6.0 Video SR 2.0 distilled (BF16 restoration: two baked PiFlow steps, NABLA attention, clips & stills) |
| `arch/ltx2` | `/v1/videos` | LTX-2.5 base & distilled (IQ8R, video + stereo audio, LoRA support) |
| `arch/wan` | `/v1/videos` | Wan 2.2 TI2V-5B (text-to-video & first-frame I2V, 24 fps MP4, UniPC BH2) |
| `arch/flashvsr` | `/v1/videos`, `/v1/images/edits` | FlashVSR+ turbo (BF16, streaming one-step video super-resolution) |
| `arch/breeze` | `/v1/audio/speech`, WS | Breeze-TTS-2 (BF16, 24 kHz mono, streaming + live `/v1/audio/speech/stream`) |
| `arch/fishomni` | `/v1/audio/speech` | Fish Audio drama-3 (int8, 44.1 kHz mono, speaker tags & voice cloning) |
| `arch/ming3tts` | `/v1/audio/speech` | Ming-3.0-TTS 0.5B (BF16, 44.1 kHz mono, streaming; preset, IP and designed voices, `instructions`, `language`, zero-shot cloning from `references`; long inputs read 24 words a piece) |
| `arch/minimaxmusic3` | `/v1/audio/speech` | MiniMax-Music3 (BF16, 44.1 kHz stereo songs from lyrics + prompt) |
| `arch/voxcpm2` | `/v1/audio/speech` | VoxCPM2 (BF16 / IQ8R, 48 kHz mono, streaming; plain TTS, voice design via `instructions`, continuation and isolated reference cloning from `references`) |
| `arch/hunyuan3d2` | `/generate`, `/send` | Hunyuan3D-2 3D shape generation |

## Embeddings, Rerankers & ASR

| Plugin | API | Models & Highlights |
|---|---|---|
| `arch/embgemma2` | `/v1/embeddings` | EmbeddingGemma 2 (BF16, text/image/video/audio embeddings) |
| `arch/qwen3_embed` | `/v1/embeddings`, `/v1/rerank` | Qwen3-Embedding & Qwen3-Reranker (0.6B, 4B, 8B; BF16 or experimental FFN IQ8R) |
| `arch/nemotron35_embed` | `/v1/embeddings`, `/v1/rerank` | Nemotron-3.5-Embed (1B/8B, text + Pixtral vision) & Rerank 8B |
| `arch/nomicbert` | `/v1/embeddings` | `nomic-embed-text-v2-moe` (BF16) |
| `arch/modernbert` | `/v1/embeddings`, `/classify` | ModernBERT encoders and sequence classifiers (BF16) |
| `arch/qwen3asr_bf16` | `/v1/audio/transcriptions`, `/v1/realtime`, `/v1/audio/align` | Qwen3-ASR 1.7B (BF16, 30 languages, batch & live WebSocket transcription); Qwen3-ForcedAligner-0.6B (word times of a known transcript, 11 languages, clips up to 300 s) |

| `arch/cohereasrv2_bf16` | `/v1/audio/transcriptions`, `/v1/chat/completions` | Cohere Transcribe 2 (BF16, 14 languages, batch transcription with word timestamps). The whole model runs on a card: `attn_dense` at head_dim 160, `conv2d` serving `groups`, `conv1d_dw` in its symmetric form, `qk_norm_rope` in neox form at `rot/2 = 80` and `conv1d` at a padded stride of one now have device kernels, and `subframe_expand` and `seg_groupnorm` are new in `libgeneric`. Its word starts agree with the host's to 2.3 ms on average over 924 words |

---

## Per-Model Notes & Traps

### Relic-Y2K-20B-Chat (`relicy2k`)

The [General Reasoning checkpoint](https://huggingface.co/GeneralReasoning/Relic-Y2K-20B-Chat/tree/cbaa70b4916569483293b65ea74b383b87b7364f) reports `model_type=qwen3` and `architectures=["Y2kSwaForCausalLM"]`. Each group of five layers uses four 1,024-token windows (RoPE base 10,000) followed by one full-attention layer (base 1,000,000). Both use absolute positions and Q/K RMSNorm.

Set `CHECKPOINT` to the local checkpoint directory. For BF16, omit the recipe and use a separate output file. Add `--plan-only` to inspect the mapping without writing weights.

```sh
export RADIANCE_HOME="$PWD/build/radiance_home"
build/bin/rad-convert "$CHECKPOINT" --cpu --kernels libref --max-spec 0 \
    --chat-template "$CHECKPOINT/chat_template.jinja" -o relic-bf16.rad
```

For IQ8R-V4, set `CALIB` to the directory of BF16-domain RADGRAM2 files for this checkpoint (see [calibration](TOOLS.md)). The [recipe](../data/recipes/relic-y2k-20b-iq8r-v4.recipe) rotates the transformer linears with FWHT128, leaves the int8 output head unrotated and keeps the token embeddings in BF16.

```sh
CALIB="${CALIB:?set CALIB to the Gram directory}" build/bin/rad-convert "$CHECKPOINT" \
    --cpu --kernels libref --max-spec 0 --chat-template "$CHECKPOINT/chat_template.jinja" \
    --recipe data/recipes/relic-y2k-20b-iq8r-v4.recipe -o relic-iq8r.rad
```

Use one GPU for IQ8R-V4. The 22,400-wide down projection has 175 groups of 128, so equal TP2 shards would split a scale group. For a 32 GiB card, save this as `relic.yaml` and run `build/bin/radiance --config relic.yaml` from the directory containing the container.

```yaml
models:
  chaty2k:
    model: relic-iq8r.rad
    tp: 1
    cards: [0]
    placement: all_vram
    max-model-len: 32768
    max-num-batched-tokens: 512
    max-num-seqs: 1
    kv-cache-dtype: bf16
    num-speculative-tokens: 0
```

### Poolside Laguna S 2.1 (`laguna`)

The plugin declares the BF16 checkpoint and one IQR form: `data/recipes/laguna-s2.1-iq4r-v4.recipe` quantises the 47 routed layers' experts to IQR-V4, leaving the attention trunk, layer 0, the shared expert, embeddings and head at BF16. That is the large win — the experts are most of the 118B — and the first recipe is uncalibrated (no `$CALIB`), so it is a starting point rather than the measured-quality recipe.

```sh
build/bin/rad-convert /srv/models/hf/Laguna-S-2.1 \
  -o laguna-s2.1-iq4r.rad \
  --recipe data/recipes/laguna-s2.1-iq4r-v4.recipe \
  --set quantization_config.quant_method=w8a8 \
  --set quantization_config.fmt=fwht128 \
  --max-ctx 262144
```

The checkpoint's `tokenizer.json` uses `(?:\r?\n)+(?!\r?\n)`, a two-codepoint lookahead Radiance's tokenizer regex does not accept. Replace it with `(?:\r?\n)+(?!\r|\n)` and pass the file with `--tokenizer`; copy `tokenizer_config.json`, `special_tokens_map.json` and `chat_template.jinja` beside it so the BOS/EOS ids and chat template are baked.

The DFlash drafter is bundled with `--draft-model /path/to/Laguna-S-2.1-DFlash` (`Laguna-XS-2.1-DFlash` for XS 2.1) and `--max-spec 7` (the trained block is 16, so 1 anchor + up to 15 drafts; a shorter block is valid). It is BF16 and shares the target's embedding and lm_head.

TP 1/2/4/8 splits query heads, experts and the dense layer-0 FFN; the router stays replicated. A calibrated IQR recipe and IQ8R trunk linears are not declared yet and are refused at declare. The full 1M context is a large KV commitment — at `kv-cache-dtype: i8` it is about 96 GiB — so 128K–262K is the practical starting point on four cards.

### Mistral NemoChonk-Nano-95B-A7B-Preview (`mistrallarge5`)

The release is Mistral's consolidated format: `params.json`, `consolidated-*.safetensors` and `tekken.json`, with no `tokenizer.json` and no chat template. The plugin serves the model from Mistral's native release: `rad-convert` reads `params.json` and the `consolidated-*` shards directly. The tokenizer, template, reply parsing, the vision tower and the MTP head's declares are in place. Full-model parity with a PyTorch reference is in progress, and the gfx1201 rows in `libr4d` are under GPU bring-up.

**Tokenizer.** Convert `tekken.json` (Tekken v15, 262144 ids: 1000 specials, then BPE rank r at id r + 1000) to a HuggingFace `tokenizer.json` (plus a `tokenizer_config.json` naming `<s>` / `</s>`, read from the same directory) and pass it to `rad-convert`:

```sh
python3 tools/tekken_to_hf.py /srv/models/NemoChonk-Nano/tekken.json /srv/models/NemoChonk-Nano/hf-tok --chat-template deploy/chat-templates/mistrallarge5.jinja
rad-convert /srv/models/NemoChonk-Nano -o nemochonk-nano-native.rad \
    --recipe data/recipes/nemochonk-nano-native.recipe \
    --tokenizer /srv/models/NemoChonk-Nano/hf-tok/tokenizer.json \
    --chat-template deploy/chat-templates/mistrallarge5.jinja
```

Run `rad-convert` from the repository root (the recipe names codebook files from there). The release's `qscale_weight` tensors are reported as unread; that is expected.

`tools/tekken_to_hf.py` writes `add_bos_token: true`, so a raw `/v1/completions` prompt starts with one `<s>`. A chat render drops the template's own `<s>` before the tokenizer adds its BOS, so the chat prompt has one too (`core/server/oai.cpp`).

Tiktoken merges the lowest-ranked pair; the converter writes every two-token split of every token as a merge, ordered by the merged token's rank, with `ignore_merges`. That is the same encoder. The pre-tokenizer is `config.pattern` (right-aligned digit groups of three). It carries a dead `\p{N}{1,2}` after the digit rule, which the loader drops with the rule. Specials are added tokens: template literals become control ids, and caller text that spells them stays text, as `mistral_common` encodes it. Checking against `tools/tekken_ref.py`, an independent tiktoken-style encoder that reads `tekken.json` directly, gave identical ids and an exact decode round trip on 17 files (about 290 KB: prose, code, numbers, 10 scripts, emoji, whitespace, every named special, fuzz), with special parsing both on and off (`rad-tokcheck --hf-dir … --roundtrip`, see [`docs/TOOLS.md`](TOOLS.md)).

**Recipes.** `nemochonk-nano-native.recipe` keeps the trunk BF16 as stored (63.1 GB). `nemochonk-nano-iq8r.recipe` (by 1337hero) puts the trunk's 152 large linears (`gdp_in`, `gdp_out`, `attn_qkv`, `attn_output`, `attn_idx_wq_b`, the dense `ffn_up`/`ffn_down`, `ffn_latent_in`, `ffn_up_shexp`) into IQ8R (60.2 GB); `ffn_latent_out` and `ffn_down_shexp` cannot be int8 (their inputs have no int8 pair). `nemochonk-nano-iq8r-head.recipe` adds the LM head as int8 with a bf16 scale per 128 of K, unrotated (59.5 GB); the plugin serves whichever head encoding the container holds, and the MTP draft reads the same head. In every recipe the routed experts are Mistral's MXFP4 bytes, copied. Convert the IQ8R recipes with `--set quantization_config.quant_method=w8a8 --set quantization_config.fmt=fwht128`.

**Serving on 2x R9700 (TP2).** Set `placement: expert_tiered` and `host-pool-mib` explicitly (32-40 GiB; on auto the pool is too small for the experts and startup runs out of memory). `vision-tower-placement: ram` moves the Pixtral tower (3.1 GiB a rank) to host memory and gives that VRAM to the cache and experts. `num-speculative-tokens: 2` was the fastest MTP depth for mixed traffic. `max-num-seqs: 8` lets eight streams run instead of queueing behind four. `kv-cache-dtype` does not reach the sparse-MQA cache yet (`fp8` is refused, `i8` has no effect), so the cache stays BF16. The plugin declares chained launches (`chain_pays = always`). A decode profile on the BF16 trunk put the dense trunk GEMMs, not host-tiered experts, as the largest per-token cost; putting every expert on the cards did not speed decode, which is why the 8-bit trunk and head help.

Measured on 2x R9700 at 210 W, TP2, MTP 2, eight sequences, a short T0.7 probe (single stream / 4 streams / 8 streams, prefill at 2K tokens):

| container, image | tok/s | prefill tok/s |
|---|---|---|
| native, before chaining | 105 / 272 / 415 | 4.9K |
| IQ8R trunk, before chaining | 122 / 312 / 456 | 5.6K |
| IQ8R trunk + int8 head, chained | 141 / 325 / 543 | 5.6K |

**MTP.** The release's one-layer MTP head (`mtp_linear`, `mtp_norm*`, `mtp_layers.0.*`: an SDSA mixer and a shortcut MoE on one residual stream, sharing the trunk's embedding and head) is a serial drafter, `arch/mistrallarge5/rad_block_ml5_mtp.h`. `rad-convert` declares at `--max-spec 4` by default and so writes it. Speculative decoding is served. Under speculation the core gives a recurrent group two state copies, so `gdp_update` runs in its anchor form (`state_form "anchor"`): column 0 holds the committed state, and each step first replays the previous step's accepted tokens (one record a token: log-decay and the normalised k, v, beta of each Householder step) before its own tokens. The probe states the head's depth (3) when the container carries it, so `num-speculative-tokens: auto` uses it; `spec-ngram` is served too. On 2x R9700 at TP2 (greedy, 256 tokens) the text matched the non-speculative run at every depth from 1 to 5; depth 2 was fastest on prose, lists and JSON and at 4 streams (about 82-110 tok/s single stream, 263 tok/s at 4 streams, against about 62 and 205 without speculation), and depth 3 was 2 % faster on code only. Later positions accept less (often under 0.3 past the third draft), so `num-speculative-tokens: 2` is the better default for mixed traffic. Its draft core and index caches follow the trunk's `kv-cache-dtype` (the checkpoint states `mtp.dsa.fp8_kv_cache: false`; vLLM serves it FP8 anyway). The head's logits match `nemochonk-ref/golden/mtp_ref.py` (cos 0.99997, same greedy drafts over three rounds) given the same trunk hidden; that reference accepts 76 % / 48 % / 29 % of drafts 1-3 on a greedy continuation, about 2.5 tokens a verify step.

**Both drafters in one container.** `rad-convert ... --draft-model <DFlash2 checkpoint> --both-drafters` writes the MTP head beside a DFlash2 drafter instead of dropping it, about 1.2 GiB more than either alone. A serve runs one of them, chosen by the plugin option `drafter`: `dflash2` (also `auto`), or `mtp`. The other's weights are not loaded.

**Template.** `deploy/chat-templates/mistrallarge5.jinja` renders prompts that match a restatement of `mistral_common`'s v15 rules (`InstructTokenizerV15` and `InstructRequestNormalizerV15`); `tools/mistrallarge5_chat_check.py` checks the template string for string against that restatement. `mistral_common` itself is not installed or run here.

- `<s>`, then each system message in place as `[SYSTEM_PROMPT]…[/SYSTEM_PROMPT]`.
- Before the first user turn: `[AVAILABLE_TOOLS][…][/AVAILABLE_TOOLS]` (tools as `{"type","function":{"name","description","parameters"}}`, Python `json.dumps` spacing), then `[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]`.
- `[INST]…[/INST]`. Consecutive user turns are joined by a blank line.
- An assistant turn is `[THINK]reasoning[/THINK]`, then content, then `[TOOL_CALLS]name[ARGS]{json}` for each call, then `</s>`. Reasoning is kept in every turn of the history.
- `[TOOL_RESULTS]…[/TOOL_RESULTS]` is written once for each result, in the order of the calls. There is no `[CALL_ID]` in v15.
- No generation prompt: the model writes its own `[THINK]`.
- `reasoning_effort` takes `low`, `high` or `max`. Left unset, it is `high`, which is still written. Any other word is refused. Radiance's probe finds that ladder and the default.
- The model has no off level. `enable_thinking: false` (Radiance's spelling of a client's `none` / `minimal`) renders `low`.
- A `json_schema` template kwarg (an object) goes into the settings ahead of `reasoning_effort`, as `mistral_common` writes a `response_format`. The server does not fill it from `response_format`; structured output goes through the grammar.

**Replies.** `arch/mistrallarge5/chat.h` is the plugin's `RadChatFormat`. It declares `[THINK]`/`[/THINK]` reasoning that the model opens, and object-form calls `[TOOL_CALLS]NAME[ARGS]{…}` with no close (the object ends the call), so parallel calls run back to back. `[TOOL_CALLS]` ends an unclosed think block, and the lazy grammar triggers on it. These are the rules of vLLM's `MistralParser`. The plugin exports it (`RAD_ARCH_CHAT_FORMAT` in `mistrallarge5.cpp`), and it must: the template names `[TOOL_CALLS]` and `[THINK]`, so llama.cpp's hand-written Mistral handler claims it and the template analysis declines to describe it. Without the declaration, replies come back as unsplit content and every request with tools is refused. Tested in `tests/mistrallarge5_chat_test.cpp`. To check a container offline, run `rad-chatparse --request REQ.json --rad MODEL.rad --reply FILE`. It covers the prompt, grammar, buffered parse and SSE reassembly, with no weights.

**Requests.** `reasoning_effort` `low`/`high`/`max` passes straight to the template. Unset means `high`. `none`/`minimal` set `enable_thinking: false`, which renders `low`. Any other word is a 400 that names the three levels. Clients that send OpenAI's `medium` (or `xhigh`) need a deployment map, such as `reasoning-effort-map: medium=high,xhigh=max`. `tool_choice: required` or a named function gives a whole-turn grammar (reasoning, then calls). `auto` gives a lazy grammar that triggers on `[TOOL_CALLS]`. The stream carries `reasoning_content` and `tool_calls` deltas. Call ids are the server's, because v15 writes no `[CALL_ID]`. The parser differs from vLLM's in four places, all off the model's normal path:

- It keeps trailing whitespace inside reasoning, where vLLM strips it.
- It keeps a duplicate `[THINK]` inside reasoning, or a stray `[/THINK]` after the block closes, as text. vLLM absorbs them.
- It reads text after a call's closing brace as content.
- It does not accept the legacy `name{…}` form without `[ARGS]`.

**Vision.** `arch/mistrallarge5/rad_block_vision.h` serves the Pixtral tower (30 blocks, width 2048, 16 heads, 2-D rotary, 2 x 2 patch merge, tanh-GELU adapter into 3072) in BF16 under Mistral's consolidated names; q and k rows are permuted within each head at convert time so the interleaved rotary runs on `pixtral_rope`. Its rows replace the `[IMG]` placeholders' embeddings before the embedding's reduce; `[IMG_BREAK]`/`[IMG_END]` keep their text embeddings. Pictures are prepared as `mistral_common` (>= 2.0.0rc1) prepares them: sides over 1540 scaled with Python's `round`, ceiled to 28, alpha over white, OpenCV `INTER_AREA` on float pixels, CLIP mean/std (`mm::VisionConfig::pixtral_mistral_common`). A container converted before the tower was declared has no `radiance.encoder` and stays text only; reconvert to serve images. Tested in `tests/mistrallarge5_vision_test.cpp` against `nemochonk-ref/golden/vision_ref.py`.

**Open.** Whether `low` writes an empty `[THINK][/THINK]` or no block is model behavior; both parse. Images render as one `[IMG]` placeholder (single trailing image first); the `[IMG]`/`[IMG_BREAK]`/`[IMG_END]` expansion belongs to the vision path, which is not ported. Recommended sampling: `temperature 1.0`, `top_p 1.0`, `min_p 0.005`.

### Qwen3-VL (`qwen3vl`)
Convert BF16 checkpoints with `data/recipes/qwen3vl-32b-w4a8.recipe` (`rad-convert <hf_dir> -o qwen3-vl-32b-w4a8.rad --recipe data/recipes/qwen3vl-32b-w4a8.recipe --max-ctx 262144`). Set `mm-max-patches: 0` in YAML for a text-only deployment; no speculative drafter is paired.

### Cohere Transcribe 2 (`cohereasrv2`)
Convert it: the conformer's batch norm is folded into the per-channel affine it is in evaluation
mode, and a fold changes the stored values, so it is a recipe's decision like any quantiser's.

```sh
rad-convert <CohereLabs/cohere-transcribe-2.0> \
    --tokenizer2 <CohereLabs/cohere-transcribe-2.0>/alignment_tokenizer/tokenizer.json \
    --chat-template data/cohereasrv2-chat-template.jinja \
    --recipe data/recipes/cohere-transcribe-2-bf16.recipe \
    -o cohere-transcribe-2-bf16.rad
```

The chat template is the repository's rather than the checkpoint's, and without it
`/v1/chat/completions` answers 501. The checkpoint's reads the decoder prompt's `language` and
`transcript_mode` off a content block this engine's chat message does not carry, so it raises on the
capability probe's own one-message conversation; and it builds each marker by concatenation, which
leaves `<|` and `|>` as ordinary text and costs 17 tokens for the prompt's five. Send them as
`chat_template_kwargs`.

The recipe is two lines (`a.blk.*.bnm` and `a.blk.*.bnv`, `cast dtype=bf16`): `(x - mean) /
sqrt(var + eps) * gain + bias` is `(x - mean') / std'` with `std' = std / gain` and
`mean' = mean - bias * std / gain`, so the model serves the norm with a channel norm and no eps,
and the four tensors the checkpoint ships become two vectors. `--tokenizer2` bakes the alignment
vocabulary in, which is what the word-timestamp heads read their labels through; a container without
it has no word timestamps, and neither has the route that would ask for them.

Its encoder is declared with `cross`, which is what tells the core the clip is not in the token
stream: every sequence stages the whole item each step and the decoder's cross-attention reads the
rows, so `RadBatch::mm_cu` bounds one sequence's item rather than a run of tokens. The 1280-to-1024
bridge is part of the encoder pass, so `n_embd` is the width the decoder reads. Word times are the
encoder pass's `align_out` / `bound_out` read back onto the item and turned into seconds by
`core/mm/align.cpp` once the decoder has produced the transcript; `/v1/audio/transcriptions` with
`timestamp_granularities[]=word` returns them as `words`. Reference parity lives in
`tests/mkcoheregoldens.py` and `tests/cohereasr_golden.h`.

### Qwen3-Embedding & Qwen3-Reranker (`qwen3_embed`)
Serve Hugging Face checkpoints directly (`tp: 1`), or quantise FFNs with `data/recipes/qwen3-retrieval-ffn-iq8r-rtn.recipe`. Reference parity scripts live in `tests/gen/qwen3_retrieval_reference.py` and `tests/gen/mkqwen3retrievalgolden.py`.

### Recursive Flint (`flint`)
Convert with `data/recipes/flint-iq8r.recipe`, adding `data/flint-zero-bias.safetensors` (`--add`) and `deploy/chat-templates/flint-chat-template.jinja` (`--chat-template`). Uses sink attention with a 513-token sliding window; serve via `radiance.yaml` (`tp: 2`, `kv-cache-dtype: i8`).

The DFlash2 drafter ([incoai/Flint-DFlash2](https://huggingface.co/incoai/Flint-DFlash2)) is bundled with `--draft-model /path/to/Flint-DFlash2` and `data/recipes/flint-iq8r-df2.recipe` in place of `flint-iq8r.recipe`. It is trained at block 8, so a container that carries it speculates at depth 7 by default (one drafter forward proposes 7 tokens, which the trunk verifies); `num-speculative-tokens: 0` serves without it. On two R9700s at `tp: 2` set `num-speculative-tokens: 3`: an 8-row verify fans out over the 256 experts and costs about three plain steps, so depth 7 does not pay (126 tok/s against 139 without the drafter), while depth 3 measured 239 tok/s (Flint 1.1, IQ8R, i8 KV, greedy, one sequence). The same drafter serves Flint 1.0 and 1.1; on 1.1 it accepted 2.1 of 7 drafts a step and 1.5 of 3.

### TranslateGemma 27B (`gemma3`)
Its upstream chat template expects structured language-pair turns and rejects plain health-check turns at startup; set `override-chat-template: deploy/chat-templates/gemma3.jinja` and send formatted prompts to `/v1/completions` if needed.

### DeepSeek-V4.1-Flash (`deepseek41`) & GLM-5.3-Flash (`glm5next`)
- **DeepSeek-V4.1:** Serve with `placement: expert_tiered`, `kv-cache-dtype: fp8`, `ngram-placement: disk`, `expert-profile: data/deepseek41-expert-profile.json`, and `expert-split` on asymmetric PCIe links. For DeepSeek-V4.1-Flash-1214 with vision (`vision-tower-placement: ram`) and native DSpark block speculation (`num-speculative-tokens: 5`, `dspark-walk: "on"`), use `AustinM731/deepseek-v4.1-flash-1214-iq2xxs-vision-dspark` (uniform `IQ2_XXS` routed experts, `IQ4_NL` DSpark/Engram, BF16/F32 vision tower).
- **GLM-5.3:** Ensure `plugin/glm` is ahead of `libr4d` (`server.kernels: glm,libr4d,libavx,libref`) for fused SwiGLU and int8 MLA kernels. For native serial MTP speculative decoding (`num-speculative-tokens: 3`), use the MTP-enabled container (`AustinM731/glm-5.3-flash-iqr-v4-mtp`, which appends layer 45's 599 `mtp.*` weights to the base IQR-V4 container).

### Krea 2 Instruction Editing & Outfill (`krea2`)
Convert with `--set pipeline.krea_reference_encoder=1 --recipe data/recipes/krea-2-iq8r.recipe`. An edit container keeps its conditioning store resident (`~0.94 GiB` at 1 ref / 1 MP / 8 lanes, up to `6.3 GiB` at 2 refs / 4 MP / 8 lanes; scales linearly with `max-num-seqs`). Send `POST /v1/images/edits` with `images: [...]` (up to `image-gen-max-refs: 2`, optional `ref_boost`; masks are rejected). For Registered Outfill, pass `"outfill": {"horizontal": "center", "vertical": "center"}` (or use `scripts/experiments/krea2_outfill.py`).

### Ideogram 4.6 [dev] (`ideogram46`)
Convert the diffusers pipeline directory with `rad-convert <Ideogram-4.6-dev> --recipe data/recipes/ideogram-4.6-iq8r.recipe -o ideogram-4.6-dev-iq8r.rad` (or `ideogram-4.6-bf16.recipe`); the converter rewrites the pipeline's value orders into the plugin's (`transformer.radiance_layout = 1`), so a container from an older `rad-convert` is refused. It samples 12 Euler steps without guidance on the release's logit-normal schedule (mean `1.25 + 0.25 ln(px / 512^2)`), and references go to `POST /v1/images/edits` (up to 4, each shrunk to 2048x2048 of area and snapped to 32 px). Serves with `tp: 1` or `tp: 2`. The release's magic-prompt LoRA (a prompt rewriter for the text encoder) is not carried.

### Z-Image (`zimage`)
Convert the diffusers pipeline directory with `rad-convert <Z-Image-Turbo> --recipe data/recipes/z-image-turbo-iq8r.recipe -o z-image-turbo-iq8r.rad` (or `z-image-turbo-bf16.recipe`); the release stores its DiT and VAE f32, which an unconverted pipeline is refused for. Turbo samples 8 Euler steps without guidance at 1024x1024 by default. The base Z-Image converts the same way and wants `num_inference_steps: 50` and `true_cfg_scale: 4` in each request. LoRAs in ComfyUI's or diffusers' layout load at runtime (`max-lora-rank: 128` for rank-128 files). Serves with `tp: 1` or `tp: 2`.

### Kandinsky 6.0 Video SR (`kandinsky6sr`)
Convert with `rad-convert <Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers> --recipe data/recipes/kandinsky-6-vsr-bf16.recipe -o kandinsky-6-vsr-2.0-bf16.rad`; the optional latent upscaler is not converted. Serve with `tp: 1`. Pictures are restored in `restoration.tile_side` (512) tiles; a clip's scaled frames must have sides that are multiples of 128 (NABLA's 8x8 latent tiles), run in tiles of up to that side, and in windows of up to `restoration.clip_frames` (9) frames. Set either at conversion with `--set`. The K-VAE's temporal `k x 1 x 1` filters run as one GEMM a tap, so they round once a tap where the reference rounds once. NABLA's `vsa_select` and `attn_vsa` rows are in libr4d only, so on other cards startup refuses the model and names those ops.
### Wan 2.2 TI2V-5B (`wan`)
Convert with `rad-convert <Wan2.2-TI2V-5B-Diffusers> --recipe data/recipes/wan-2.2-ti2v-5b-bf16.recipe -o wan-2.2-ti2v-5b-bf16.rad`. Serve with `tp: 1` and `max-num-batched-tokens: 32768`. Emits 24 fps MP4 (`4 * chunks - 3` frames, up to 31 chunks, max 1280x704, sides divisible by 32); pass `input_reference` for first-frame I2V.

### SeedVR2 3B & 7B (`seedvr2`)
Convert ComfyUI-SeedVR2's release as shipped: `rad-convert seedvr2_ema_3b_fp8_e4m3fn.safetensors --add ema_vae_fp16.safetensors --add pos_emb.pt --recipe data/recipes/seedvr2-3b-fp8.recipe --set seedvr2.tile_side=1024 --max-tok 4096 -o seedvr2-3b-fp8.rad` (or `seedvr2-3b-bf16.recipe`). 7B converts the same way: `seedvr2_ema_7b_fp16.safetensors` with `seedvr2-7b-bf16.recipe`, or `seedvr2_ema_7b_fp8_e4m3fn.safetensors` with `seedvr2-7b-fp8.recipe` (and their `sharp` variants; not the `mixed_block35` files, whose last block is F16). `seedvr2.seed` fixes a still's noise. `--set restoration.clip_frames=N` also restores clips of up to N frames, with `--max-tok` at `58 + rows * (1 + (N + 2) / 4)` for `rows = (tile_side / 16)^2`. Serve with `max-num-batched-tokens` at the `--max-tok` it was converted with.

### FlashVSR+ (`flashvsr`)
Put the release's `turbo/dit.safetensors`, `turbo/lq_proj_in.safetensors` and `TCDecoder.ckpt` beside the FlashVSR_plus repository's `prompt_tensor/posi_prompt.pth` in one directory and convert it with `rad-convert <dir> --recipe data/recipes/flashvsr-plus-bf16.recipe -o flashvsr-plus-bf16.rad`. A clip on `/v1/videos` runs in windows of 16 frames, each reading the 5 frames before it and carrying the attention cache and decoder state into the next, so the windows join without cross-fades; frames are padded to multiples of 128 px, and a clip larger than `flashvsr.tile_side` (1024) a side runs in overlapping tiles, every window of one before the next. A picture on `/v1/images/edits` runs as a one-frame clip a tile at a time.

### EXL3-V3 Plugins (`qwen35_exl3`, `gemma4_exl3`, out-of-tree)
Target RDNA4 (`exl3i`, `^gfx12`) with the `mad` codebook. The EXL3-V3 kernel, quantiser and architecture plugins (`exl3i`, `exl3quant`, `qwen35_exl3`, `gemma4_exl3`) are maintained out of tree and built against an installed radiance prefix (see [`docs/PLUGIN.md`](PLUGIN.md)).

### OpenAI GPT-OSS (`gptoss`)
Upstream releases ship MXFP4 experts at width `2880` (not a multiple of `256` for IQ8R / `128` for IQR-V4). Run `python3 tools/gptoss_prep.py <hf_dir> <out_bf16_dir> --pad 3072` first to dequantise MXFP4, de-interleave `gate_up` into `[gate | up]`, and zero-pad `2880 -> 3072` with exact folded RMSNorm scaling (`w * sqrt(15/16)`, `eps * 15/16`), then convert with `data/recipes/gpt-oss-20b-iq4r-v4.recipe` or `data/recipes/gpt-oss-120b-iq4r-v4.recipe` against recorded Hessians (`CALIB=<dir>`). Serve 20B with `placement: all_vram` (`tp: 1/2/4`, or Strix Halo `libhalo`), and 120B with `tp: 4, placement: all_vram, max-model-len: 131072` on 4× 32 GiB cards (or `placement: expert_tiered` on 1–2 cards).

---

# `hyv4flash`: Tencent Hy4-flash

`model_type: hy_v4_flash`, `HYV4FlashForConditionalGeneration` (HF `tencent/Hy4-flash`, 220B
parameters in 148 bf16 shards, 440 GB). `arch/hyv4flash` declares the release's weights, maps
them to its checkpoint tensors and serves the text trunk at one, two or four ranks on bf16 weights
(below, "The graph" and "Tensor parallelism") and its DFly2 drafter ("DFly2, the Hy4-flash drafter"). The reference is transformers' `modeling_hy_v4_flash.py` (pull request 50903 at c2ec8505;
the 5.23.0 release has `hy_v4` only), which does not load the drafter.

```
42 layers over hc_mult 4 streams of 3072, vocab 120832 (lm_head not tied), rms_norm_eps 1e-5
  hyper-connection (iHC), two a layer and one before the head: fn [8, 12288], base [8], scale [2]
    mixes = fn(streams) * rsqrt(mean(streams^2) + rms_norm_eps)      one scalar a token, all in f32
    read  = sigmoid(mixes[:4] * scale[0] + base[:4]) + hc_eps        x = sum(read_i * stream_i)
    write = hc_magnitude 2 * sigmoid(mixes[4:] * scale[1] + base[4:]) + hc_eps
    stream_i += write_i * block(norm(x))       no mixing matrix between the streams
  attention, gated MLA: q_a 3072 -> 1024, RMS norm, q_b -> heads * 256
    kv_a 3072 -> 512 + 64: the latent (RMS-normed) and one rotary key every head shares
    kv_b 512 -> heads * (192 + 256): a head's key without position, then its value
    rotary on the trailing 64 of the 256, interleaved pairs, 3-D M-RoPE sections 12/10/10
    one learned sink logit a head, joined to the softmax and dropped after it
    out = post_proj_norm(o_proj(attn * sigmoid(linear_gate(x))))     the gate is heads * 256 wide
    12 sparse layers (0, 1, then every fourth from 5): 32 heads, theta 1e7, a compressed indexer
    30 sliding layers: 64 heads, theta 1e4, the last 512 keys
  compressed indexer: token keys 3072 -> 128, RMS norm, cached a token; groups of 4 by slot,
    pooled = key_norm(sum(value(k) * softmax(gate(k) + intra_group_ape)))   f32 throughout
    16 query heads of 128 from the q_a latent, rotary on the trailing 64 (a group at its first
    token's position), score = sum_h head_weight_h * relu(q_h . key), 1/sqrt(16 * 128) on the weights
    a query keeps its 511 best closed groups and its own; dense while the context is <= 2048
  feed-forward: layer 0 a 13824-wide SwiGLU and a sandwich norm; 41 latent MoE layers
    router on the normed hidden state in f32: sigmoid, top 16 of 512 by score + correction bias,
      the kept sigmoids normalised to sum 1, times 3.998
    routed arm: routed_expert_down_proj 3072 -> 1536, experts 1536 -> 2 * 1536 -> 1536 with the
      gate clamped above at 10 and the up clamped to +-10, routed_expert_up_proj 1536 -> 3072
    shared expert on the hidden state, 3072 -> 1536 -> 3072, unclamped
    out = combine_output_norm(routed + shared)
  Engram, added to all four streams in front of layers 1, 11, 21 and 31:
    ids = token_map[the token and its two predecessors]; an id past the map, or before the start
      of its document, is the pad's
    bigram and trigram: xor of id * multiplier, modulo 8 primes each -> 16 rows of 96 from one
      table a layer (165M rows), each an E4M3 round trip, RMS-normed by its head's gain
    key_c = norm_key_c(key_proj_c(e)), gate_c = sigmoid(sqrt-compressed (key_c . norm_query_c(stream_c)) / sqrt(3072))
    value = pre_gamma * rmsnorm(value_proj(e)); stream_c += gate_c * value + branch_scale_c * value
    nothing at image, video and pad positions
  DFly2: 5 layers of the sparse geometry with a dense 9216 MLP, a fusion, a correction, a confidence head
  vision: 27 blocks of 1152 (16 heads, ff 4304), patch 16, 16385 learned positions; the projector
    is a norm, a 2x2 convolution to 4608 and a 1x1 to 3072, with a newline embedding a merged row
```

## The name map

One declared weight a role, under the names the tree's blocks use for it. A layer `l` is `blk.<l>`,
the drafter's `dfly.blk.<i>`, the tower `v.`.

| declared | checkpoint | |
|---|---|---|
| `token_embd.weight`, `output.weight`, `output_norm.weight` | `model.embed_tokens.weight`, `lm_head.weight`, `model.norm.weight` | |
| `hc_head.{fn,base,scale}` | `model.hc_head.hc_head_{fn,base,scale}` | f32 |
| `blk.l.hc_attn.*`, `blk.l.hc_ffn.*` | `hc_attn_layer.hc_pre.hc_*`, `hc_mlp_layer.hc_pre.hc_*` | f32 |
| `attn_norm`, `ffn_norm` | `input_layernorm`, `post_attention_layernorm` | |
| `attn_q_a`, `attn_q_a_norm` | `self_attn.q_a_proj`, `q_a_layernorm` | |
| `attn_q_nope`, `attn_q_rope` | `q_b_proj`, each head's 192 leading rows / its 64 trailing ones | two linears over one tensor's rows |
| `attn_kv_a`, `attn_kv_a_norm`, `attn_kv_b` | `kv_a_proj_with_mqa`, `kv_a_layernorm`, `kv_b_proj` | `attn_kv_b` plain bf16 only |
| `attn_gate`, `attn_output`, `attn_post_norm`, `attn_sinks` | `linear_gate`, `o_proj`, `post_proj_norm`, `learnable_sink_param` | |
| `index_query_nope`, `index_query_rope` | `compressed_indexer.query_projection`, each head's 64 leading rows / its 64 trailing ones | sparse layers |
| `index_head`, `index_key`, `index_key_norm` | `head_weight_projection`, `token_key_projection`, `token_key_norm` | sparse layers |
| `index_pool_value`, `index_pool_gate`, `index_pool_norm`, `index_ape` | `key_value_projection`, `key_gate_projection`, `key_norm`, `intra_group_ape` | f32 |
| `ffn_gate_up`, `ffn_down`, `ffn_post_norm` | `mlp.gate_proj` + `up_proj`, `down_proj`, `post_fc2_norm` | layer 0 |
| `glm_router.weight`, `glm_router.correction` | `mlp.gate.weight`, `mlp.gate.e_score_correction_bias` | bf16 weight, f32 correction (GlmRouter) |
| `ffn_latent_in`, `ffn_latent_out` | `mlp.routed_expert_down_proj`, `mlp.routed_expert_up_proj` | |
| `ffn_gate_up_exps.<e>`, `ffn_down_exps.<e>` | slice `e` of `mlp.experts.gate_up_proj` [512, 3072, 1536] and `down_proj` [512, 1536, 1536] | one movement unit an expert |
| `ffn_gate_up_shexp`, `ffn_down_shexp`, `ffn_post_norm` | `mlp.shared_experts.gate_proj` + `up_proj`, `down_proj`, `mlp.combine_output_norm` | |
| `engram_table`, `engram_token_map` | `engram_layer.multi_head_embedding.embedding`, `lookup_table` | |
| `engram_head_norm` [16 * 96] | `lookup_per_head_norms.0..15`, joined | |
| `engram_key.{weight,bias}` [4 * 3072, 1536] | `key_projs.0..3`, joined | one GEMM for the four streams |
| `engram_key_norm`, `engram_query_norm`, `engram_branch_scale` [4 * 3072] | `norm_key.0..3`, `norm_query.0..3`, `unified_per_hc_scales.0..3` | |
| `engram_value.{weight,bias}`, `engram_value_gain` | `value_proj`, `unified_pre_gamma` | |
| `engram_mult`, `engram_vocab_sizes`, `engram_offsets` | `engram.<l>.hash_multipliers`, `head_vocab_sizes`, `head_offsets` of `rad-convert --add` | i64; optional at convert, a step without them fails by name |

Traps:

- **The checkpoint's names are not the transformers port's.** The port renames at load:
  `linear_gate` is its `gate_proj`, `learnable_sink_param` its `sinks`, `hc_attn_layer.hc_pre` its
  `attn_hc`, `vit` its `vision_tower`, and the layers sit under `model.layers`, not
  `model.language_model.layers`. The map above is against the files.
- **`routed_expert_down_proj` is the latent's input.** It narrows 3072 to 1536 in front of the
  experts (the port's `pre_expert_proj`), and `routed_expert_up_proj` widens their sum back. An
  expert's own projections are the stacked `experts.gate_up_proj` and `experts.down_proj`.
- **The config calls the sparse layers `deepseek_sparse_attention`**, the port `indexed_attention`.
  `swa_pattern` says the same as `layer_types`; the plugin reads `layer_types`.
- **`engram_layer_ids` are one above the layer.** Id 2 is the memory in front of layer 1
  (`model.layers.1.engram_layer`), and `engram_layer_head_vocab_sizes` is keyed by the id. Each
  layer's table is the sum of its 16 moduli: 164994380, 164999008, 165004086 and 165008942 rows.
- **The Engram hash is not in the checkpoint.** The multipliers are drawn at load from NumPy's
  generator, seeded `engram_seed + 10007 * id` and bounded by the compressed vocabulary the token
  map spans (92620 ids for 120818 tokens; the embedding has 120832 rows, and an id past the map
  reads as the pad's). `data/hy4flash_engram_tables.py` writes them for `--add`.
- **Every Engram row is read through E4M3.** `engram_fp8_embedding` quantises each looked-up row of
  96 under its own absmax scale and back, so the bf16 table is not what the model sees.
  `hy4-flash-bf16.recipe` stores E4M3 rows, which is that round trip to within one code step: the
  port divides in bf16 before the cast and `rtn` divides exactly, and on 200,000 rows of layer 1's
  table 2.9% of the codes differ (1.5% of the rows' norm; the round trip itself is 2.6% from the
  bf16 rows). The container with no recipe is the exact reference.
- **The indexer's pooling and the hyper-connections are f32** in the files and stay so in the
  reference whatever the model's dtype; a recipe that quantises them changes which groups a query
  recalls. The recipes of record leave them alone.
- **`engram_fp8_embedding` aside, the release is plain bf16** with no `quantization_config`; Tencent's
  `Hy4-flash-FP8` is another repository, which this plugin has not been run on.

## The graph

One step, as `arch/hyv4flash` issues it (the blocks are `hyv4flash_attn.h`,
`hyv4flash_indexer.h`, `hyv4flash_moe.h`, `hyv4flash_engram.h`, `hyv4flash_common.h`):

```
embed_lookup -> copied into every stream (cast a stream)
per layer
  [Engram] engram_ids (the layer's own CONV history), embed_lookup_q over the ids, for a bf16 table
           the E4M3 round trip (quant_act_fp8 one group a row, dequant), engram_norm,
           gemm_nt_bias key and value, engram_gate into the streams
  ihc_pre (hc_attn), rmsnorm (attn_norm)
  q_a, rmsnorm, q_nope / q_rope; kv_a, rmsnorm on the latent, rope (gptj) on q_rope -- under
  `rope_rows`, its row-form name -- and on the key,
  kv_store of the row [latent | key] as one KV head of (512 + 64) / 2; attn_gate
  [sparse] index_key, rmsnorm, qsa_work, idx_pool_gated into the indexer cache, qsa_tail_store;
           selecting: index_query_nope / _rope, rope_rows, index_head, idx_score,
           qsa_select(own 1)
  absorbed:     mla_project_kv absorb, mla_attn_paged_sink (window) or mla_attn_sel_sink, expand
                and gate_mul as one mla_expand_gate (libr4d fuses it; libref / libavx run the pair)
  non-absorbed: the latent copied, gemm_nt kv_b, mla_kv_split, the query assembled, attn_kv_sink
  gate_mul (the rows no mla_expand_gate gated), attn_output, rmsnorm (attn_post_norm), ihc_post
  ihc_pre (hc_ffn), rmsnorm (ffn_norm)
  layer 0: ffn_gate_up, silu_mul, ffn_down; else ffn_latent_in, MoeFP8 (GlmRouter over x, the
           bf16 experts' clamped SwiGLU), ffn_latent_out, the shared expert, add
  rmsnorm (ffn_post_norm), ihc_post
ihc_pre (hc_head), rmsnorm (output_norm), gather_rows, logits_gemm
```

- **Which attention.** Decode and verify rows are absorbed. A step whose prefill sequences all start
  at position 0 (one row at 0 each, read from `RadBatch::positions_h`) runs those rows non-absorbed;
  a chunk with a cached prefix is absorbed (no op serves the read of cached rows back into a
  contiguous key block). That is a speed choice, not a numerical one: both paths write the same
  cache rows, and the chunked-prefill harness runs (chunk 16 on `mini`, `mini6`) are within the
  same tolerance of HF as the one-shot ones. A paged gather of the cached latent rows belongs to
  the non-absorbed prefill kernel's tuning (WP16), if profiling shows the expansion pays there;
  with `mla_project_kv` on WMMA (WP16.3) an absorbed chunk of 1024 tokens behind a cached 1024 is
  31 ms on gpu-mini at TP1 (66 before), which leaves little for such a gather to win. The sparse layers attend through the indexer's selection for every row
  once the step's longest context passes `compressed_indexer_group_topk * ratio` (2048; HF's
  `candidate_topk`), densely below it, where the selection would take every closed group.
  `RADIANCE_HY4_PREFILL=absorbed` sends every row down the absorbed path.
- **The expansion and the gate.** The absorbed rows take `mla_expand_gate`: on libr4d the expansion
  stores the gated product directly, byte for byte the pair it replaces (one launch a layer less);
  the host libraries run the pair under the one op. `RADIANCE_HY4_EXPAND_GATE=0` issues the pair. libr4d's `mla_project_kv` sums on WMMA
  (WP16.3), in a different order from libref but row by row: a token's bytes are the same at any
  M, so verify rows still equal decode rows.
- **The caches.** The sliding layers' latent rows in a `RAD_KV_WINDOW` group (block 16, window
  `sliding_window` = 512 keys with the own one), the sparse layers' in a full group of block 4, so
  a page is an indexer group and `qsa_select`'s table is the attention's; the indexer's pooled keys
  in a full group of block 4 (one key a page); its raw-key tail a linear state of `4 + n_spec` rows;
  each Engram layer's token history a CONV state of two ids.
- **Streamed sparse KV** (`--kv-resident N`, [KV-STREAMING.md](KV-STREAMING.md)). The plugin's
  probe says it can stream (`kv_stream_ok`), and the sparse latent group streams as GLM-5.3's MLA
  does: `kv_store_streamed` writes the host mirror always and the ring slot where the block is
  resident, and a pass on the ring (decode, verify) resolves the selection between `qsa_select`
  and `mla_attn_sel_sink` (`kv_resolve`, with `qsa_select`'s entry count; `sel` rewritten to ring
  slots). Such a pass attends through the selection at every context, also at or below the dense
  limit, where the selection is every closed group and so the dense result
  (`mla_attn_paged_sink` at window 0 and `mla_attn_sel_sink` over a full table give the same
  bytes); the dense kernel would read block ids as ring slots. Prefill and mixed steps take the
  stage (block-id addressing, no resolve), as on the resident path. The sliding group is a window
  and never streams; the indexer's key cache is read whole every step and stays resident
  (`rad_kv_group_dense_read`). Like every streamed model, a context under the ring's floor of
  32 768 tokens does not stream.
- **iHC junction at TP4** (WP16.2). `ar_rmsnorm_ihc_junction` (the all-reduce fused into the
  junction) is used at world 1..2 by default (`rmsnorm_ihc_junction` at world 1). It has not run on
  four cards, so at world 4 the plugin issues the tested chain (add, standalone exact `all_reduce`,
  plain `rmsnorm_ihc_junction`) unless `RADIANCE_HY4_JUNCTION_TP4=1`; `RADIANCE_HY4_JUNCTION=0`
  keeps the unfused chain everywhere. By-value kernel-argument structs of the wide all-reduce
  family are padding-free (a recorded pass's audit compares argument bytes).
- **Arena levels and the prefill stager.** The probe sets `shape_probe_ok`, and a sizing declare
  (`RadBuildCtx::shape_probe`) fills a thread-local model of its own, so the core declares again at
  256 and 1024 rows (4x steps below the chunk), lends the arena above a level to the expert slab
  while the steps stay that small, and arms the prefill stager for a step above the largest level
  (`placement: expert_tiered`). gpu-mini at a 3000-token chunk: 167 MiB at 256 tokens, 658 MiB at
  1024, of 1.88 GiB. `attn_kv_sink`'s `N` (the non-absorbed prefill's keys, which followed the step
  size) is a capacity in all three libraries. A calibration run refuses its sizing declares (no
  loan). The friend's plugin measured the loan at 10.6 -> 24 tok/s on the real model at TP2.
- **Shared int8 inputs and the fused int8 producers** (the friend's `q8_fed` sharing). Linears that
  read one bf16 input and the same codes (K, scale group, rotation) quantise once: q_a, kv_a and the
  gate (the attention norm's output), q_nope and q_rope (the normed q residual), and the latent and
  the shared expert's gate_up (the feed-forward norm's output); the leader writes a pair of its own
  (`trunk_codes.<role>.*`). Where libr4d serves them, the q residual's norm writes q_b's rotated
  codes itself (`rmsnorm_had_quant_i8g`, q_a then writes `q_a_raw`) and the dense and shared MLPs'
  gate writes their down's (`gated_had_quant_i8g`). MoeFP8's `router_fuse` runs the
  selection and the expert sort as one `router_sigmoid_topk_scatter` at decode and verify heights. All
  byte-identical (greedy tokens and logprobs equal on gpu-mini at TP1/TP2, drafter off and depth 5,
  bf16, 128-group int8 and IQ8R + w4nl64 containers). The q residual's `q_nope` and `q_rope`, whose
  codes are the one pair above, then go out as one launch at a decode step: `gemm_nt_q_dual` over the
  two weights and their two widths, a concatenated grid of eight-wave blocks in which a part taking
  four waves a tile carries two of its 16-row tiles and one taking eight one, so each part does what
  the block of its own launch does and both products are the two launches' byte for byte
  (`RADIANCE_HY4_FUSE_QPROJ`, `r4d_selftest`'s `gemm_iqr_dual` case comparing them at 6144/2048,
  3072/1024 and 12288/4096, the last the one pair where both parts take four waves a tile; a pass
  wider than one row stays two launches, as does a pair on an engine whose library carries no such
  row). The 128-group rotated quantisers
  (`had_quant_act_i8g`, `rmsnorm_had_quant_i8g`, the experts' `had_quant_act_fp8`) run their
  chained forms (`chained` 1, `Geom::chain_q8`), since every GEMM around them chains. Launches of a
  recorded gpu-mini decode pass: bf16 132 -> 129, int8 170 -> 148, three fewer again with the q
  pair in one launch (a layer's, 3 layers). Switches (default on):
  `RADIANCE_HY4_SHARE_CODES`, `RADIANCE_HY4_FUSED_QUANT`, `RADIANCE_HY4_ROUTER_FUSE`,
  `RADIANCE_HY4_CHAIN_Q8`, `RADIANCE_HY4_FUSE_QPROJ`. Not fused: the attention norm and the
  feed-forward norm are the junction's (`rmsnorm_ihc_junction`), and o_proj's input comes out of
  `mla_expand_gate`.
  `ffn_latent_out`'s is the one fused producer that is not a norm or a gate: the routed MoE gather
  (`moe_gather_inv_i8g`, K-19) writes the sum's rotated int8 codes and scales in the launch that
  sums it, so that linear declares no `had_quant_act_i8g`. It needs the slot table, no shared arm
  in the gather, `top_k` 16, a latent that is a whole number of the codes' 256-column waves
  (`latent % 256 == 0`), a latent its weight's scale group divides (128 or 256), and a write that
  does not fold the gather in (a fold writes no codes); else the plain gather serves and the linear
  quantises for itself. `RADIANCE_HY4_FUSE_GATHER_Q8=0` turns it off.
- **The Engram table on disk** (`ngram-placement: disk`). The ids and the gathered rows are
  host-domain buffers (as `rad_block_ple.h`'s), so libavx's host gather reads and writes them in the
  host arena; a device gather (vram, ram) reads and writes them over the link. A prefill chunk's
  `engram_ids` also hashes up to two steps of the following prompt (`RadBatch::n_ahead`) into
  `ahead_ids`, and the gather hands them to libavx's reader thread (the friend's `ahead_ids`), so the
  next chunk's rows are read while this one computes. A device gather ignores them, so the hashing
  runs only where the gather goes to the host; `RADIANCE_HY4_ENGRAM_AHEAD=0` turns it off and any
  other value hashes them at every placement (the A/B arm).
  Before this the plugin's device-domain ids made a disk-placed table crash the first prefill.
- **The pipelined prefill at TP4** (`RADIANCE_HY4_PIPE=1`, off by default). A step wider than a band
  runs as two row pieces: piece 0's junction (the `add`, the `overlap 1` exact all-reduce, the
  sandwich norm) exposed, then piece 1's junction on lane 1 beside piece 0's arms
  (`Ffn::body(c, T, r0, n)`), then piece 0's junction beside piece 1's arms, then piece 1's. Every
  collective rides lane 1, the exposed pieces too: the ranks must agree on one lane. A step of
  *one* checkpoint interval is the shape it needs (`checkpoint-interval: 4096`,
  `max-num-batched-tokens: 8192`), because the span already overlaps intervals inside a wider step.
  Measured on 4x R9700 at 4096-row pieces: pieces on lane 0 -3.2%, on lane 1 +3.9% over the same
  step run whole, and +13.5% against the shipped config with an 8192-token budget on the current
  base (4913.5 against 5577.5 t/s, three runs each; +12.0% over the same budget without the
  pieces); the cut itself is flat within 0.6% over six points, and decode is untouched (c1 146.3
  to 148.0 t/s across the three arms). It costs 0.05 GiB of arena and 0.32 GiB of the pools, but
  only if the declared graph does not depend on `max_tok` -- a row floor in the declare dropped
  the arena's 256- and 1024-token levels and held 1.9 GiB. Not bit-identical -- the cut splits the
  routed pass, so each expert's GEMM rounds its own sum
  ([TP4.md](TP4.md#the-pipelined-prefill-at-four-ranks-built-135-with-decode-untouched-off-by-default)).
- **The FP8 and INT8 indexers** (`RADIANCE_HY4_INDEXER=fp8` or `int8`; `exact`, the default, is HF's numerics). The
  key cache and the score take vLLM's IndexPool numerics on GLM's forms: `idx_pool_gated_fp8`
  keeps the pooled, normed, rotated group key in f32 and writes its 128-wide Hadamard into E4M3
  codes at a power-of-two scale in `dsa_pool`'s packed page (136 bytes a group instead of 256),
  the rotated query goes through `dsa_query` a head at a time, and `dsa_score` (16 heads, the
  head weights cast to f32 as its gates) scores the pages; `qsa_select` is unchanged. Selection is
  discrete, so FP8 moves near-ties. On `gpu-mini` (random weights, many near-ties) at 3000 tokens:
  recalled sets Jaccard 0.988 (first sparse layer) / 0.971 (second), logits KL to the exact path
  1.2e-2 mean, top-1 agreement 94.8 %, at TP1 and TP2; every tensor but the scores stays within
  the HF tolerance when HF is conditioned on the FP8 selection. The HF parity harness compares the
  exact path; the FP8 path is compared with it.
  `int8` is the same wiring with symmetric int8 codes: `idx_pool_gated_i8` writes the Hadamard-rotated key
  as int8 at an f32 scale `max(amax, 1e-4) / 127` into the same 136-byte packed page, `dsa_query_i8` does
  the query a head row at a time, and `dsa_score` at `dtype int8` scores on `v_wmma_i32_16x16x16_iu8` with
  int32 sums (`sum_h w_h relu(sq sk q.k)`). An absmax scale beat a power-of-two one in the host study.
  The comparison of exact, fp8 and int8 is in notes/idxint8.md.
- **Streamed KV on the cards** (`gpu-mini`, 60000-token prompt, `--kv-resident 32768`: a ring of
  8192 blocks under a 15104-block context): greedy tokens and logprobs are bit-identical to the
  resident run at TP1 and TP2, and with the FP8 indexer; a request's 48 decode steps resolve 94
  times with about 25 700 misses.
- **The Engram norms' eps** is `finfo(dtype).eps` in the reference (DECISIONS U1):
  `RADIANCE_HY4_ENGRAM_EPS=f32` (1.19e-7, the default: HF in f32, vLLM, llama.cpp and the friend's
  reference; the harness's parity mode), `bf16` (0.0078125, HF run in bf16) or a number.
- **Debug taps.** `RADIANCE_HY4_TAPS=1` declares a PERSIST `dbg.<key>.<l>` buffer and a copy for each
  key of the harness's tap contract (`resid`, `resid_mid`, `stream_in`, `attn_hc_x`,
  `attn_hc_post`, `attn_out`, `mlp_out`, `engram_out`, `engram_hash_ids`, `router_*`, `moe_*`,
  `index_token_keys`, `index_group_keys`, `index_sel`, `index_nsel`, `attn_*`, `ffn_*`, `embed`,
  `hc_head_out`, `final_hidden`, and `index_score`, the scores the selection read), read through
  `RADIANCE_DUMP_BUF` / `RADIANCE_DUMP_DIR`. The engine issues no step ahead while that probe runs,
  so each step's dump shows that step.
- **Host parity** (harness `ref/run_rad.py`, `notes/wp4.md`). The reference is HF in f32,
  *conditioned* on radiance's discrete decisions: on random weights the indexer's scores tie
  exactly (relu gives 0) and the router has near-ties, so HF runs again with radiance's selection
  and routing substituted, after checking that each decision is the top-k of radiance's own scores
  (the `index_score` and `router_logits` taps) and those scores are within tolerance of HF's. A
  tensor's relative L2 to that reference may be 2x what HF's own bf16 run (same decisions) has,
  logits mean KL 2e-3. Measured on `mini` and `mini6`, libref and libavx, one-shot, chunked
  prefill, prefill + 32 decode steps and decode from BOS (all green):

  | | libref | libavx |
  |---|---|---|
  | relL2 / HF bf16's, median (max) | 0.84 (1.49) | 0.84 (1.54) |
  | largest relL2, any tensor (`mini6` layer 5) | 3.9e-2 | 4.1e-2 |
  | logits mean KL, worst prompt | 6.3e-4 | 6.1e-4 |
  | decision rows differing from HF's free choice (exact ties) | 395 / 8646 (287) | 395 / 8646 (292) |

  libavx against libref directly: relL2 at most 0.93 (median 0.05) of HF bf16's distance and
  logits KL at most 1.8e-4 until their decisions first differ (a near-tie both sides break by
  their own scores); past that point the two runs are compared with HF only. The rotary tables in
  bf16 would move a tensor by 5e-4 to 1.3e-3, a twentieth of the bf16 trunk's noise: the
  f32 tables stay.
- **Quantised forms** ([below](#quantised-hy4-flash)): routed experts in the w4nl64 / w5nl64 /
  w6nl64 codebooks, rotated int8 or the IQR trellis, clamped in every layer; trunk linears and the
  lm_head int8 (the trunk also in the forms the rotated int8 GEMM decodes, the u5 trellis among
  them); the Engram table as E4M3 rows.
- **Not served, refused by name**: a world other than 1, 2 or 4, or one the heads, the dense and
  shared widths or the vocabulary do not divide; at declare a quantised kv_b (DECISIONS U2),
  embedding, Engram projection or f32 parameter, a trunk linear in a form that reads E4M3 codes
  (block fp8, MXFP4: no producer of this graph writes them), quantised experts whose width does not
  split into whole 128-column groups a rank; a library without an exact all-reduce at more ranks.
  The drafter is declined, not refused, in the cases of [DFly2](#dfly2-the-hy4-flash-drafter): the
  container still loads and speculation falls back to prompt lookup.

### Tensor parallelism

`--tp 2` or `--tp 4`:

| part | split | real model at TP2 / TP4 |
|---|---|---|
| `attn_q_nope`, `attn_q_rope`, `attn_kv_b`, `attn_gate`, `attn_sinks` | rows, whole heads a rank, contiguous | sparse 16 / 8, sliding 32 / 16 heads |
| `attn_output` | columns (the rank's heads), all-reduce behind it | |
| layer 0 `ffn_gate_up` / `ffn_down` | rows of each half / columns | 6912 / 3456 |
| shared expert `ffn_gate_up_shexp` / `ffn_down_shexp` | the same | 768 / 384 |
| routed experts, bf16 (and every calibration run) | whole experts a rank, `expert_base = rank * E / world` | 256 / 128 experts |
| routed experts, quantised | every expert a rank, gate_up by rows of each half, down by columns | 768 / 384 of 1536 columns |
| `output.weight` (lm_head) | rows by vocabulary, logits `[rows, n_vocab / world]` | 60416 / 30208 |
| streams, iHC, every norm, `token_embd`, Engram, indexer, router, `q_a`, `kv_a`, `ffn_latent_in/out`, the caches | replicated | |

Two all-reduces a layer, both exact bf16 (`exact 1`, whatever `--tp-wire` allows: the sandwich norm
behind each and the calibration read the sum): behind `attn_output`, before `attn_post_norm`, and
behind the feed-forward's sum (the dense MLP's, or the routed arm through the replicated
`ffn_latent_out` plus the shared expert's slice, one reduction for both, `MoeFP8` with
`no_reduce`), before `ffn_post_norm`. The latent caches are the same on every rank (MLA has one
latent for all heads). Quantised experts are a slice of every expert's width (768 / 384, whole
128-column groups, `Ffn::place`), each rank's routed partial summed by the same reduction; MoeFP8
serves a bf16 expert only whole. At more than one rank the taps of a rank's partial values
(`attn_gate_logits`, `moe_experts_out`, `moe_routed_out`, `moe_shared_out`) are left out and
`attn_o_proj` is tapped behind its reduction.

### Pictures and video

Served when the deployment leaves room for an encoder pass (`--mm-max-patches`) and the config
states the tower, both layer kinds' `mrope_section` and the media ids; otherwise the tower's weights
are declared alone (a container carries them) and a note says why. The reference is transformers
c2ec8505's `HYV4FlashVisionTransformer` and `HYV4FlashModel`:

```
encoder pass (hyv4flash_vision.h), P patches in segments (a picture, a video frame)
  gemm_nt_bias patch (the Conv2d over (channel, y, x)), grid_embed_sf (the 16385-row table without
    its class row, bilinear at scale_factor (size + 0.1) / 128 an axis, torch's own arithmetic)
  27 x: layernorm, gemm_nt_bias qkv (fused at convert), attn_dense within a segment, gemm_nt_bias o
        + residual, layernorm, gemm_nt_bias fc1 (exact gelu), gemm_nt_bias fc2 + residual
  rmsnorm (before_rms), conv2d_unfold 2x2, gemm_nt_bias 4608 (gelu), gemm_nt_bias 3072
  the layout: each merged row of a segment, then the image_newline (embed_lookup of the one-row table)
trunk step with media rows: embed_lookup, the encoder's rows over their placeholders (cast, an exact
  all_reduce at more ranks since the core hands rank 0 the rows and the others zeros, scatter_rows),
  then the trunk with every rope `imrope_gptj` (sections 12 10 10) at RadBatch::rope_pos, the
  indexer's groups pooled at their first token's three components (qsa_work's bpos [work, 3])
```

- **The processor** is `core/mm`'s `HyV4Flash` family: a picture through QwenVL's smart_resize into
  `[min_pixels, max_pixels]` (default 512^2 .. 2048^2) with PIL's bicubic, CLIP's mean and deviation;
  a video frame to the largest whole merged grid that never upscales and keeps the clip within its
  token budget (`hy_video_size`), 0.5 / 0.5; patches (channel, y, x), merge-block order.
- **The newline rows.** Every merged row of a picture or frame ends in one more placeholder whose
  embedding is the projector's `image_newline`; an item's rows are `rows_h x (grid_w / 2 + 1)` and
  the rotary grid wraps at that width, which is the reference's `get_rope_index` exactly: a frame is
  a block of `max(H, W + 1)` positions, the text after the media continues from its largest
  component plus one. Every placeholder, newline ones included, is the pad id (120120 or 120124),
  which the Engram hash reads and its mask excludes (`engram_ids`' `image` / `video`).
- **Measured** against HF f32 (`ref/run_vis.py --preset mini-vis`: two pictures in one prompt, a
  2-frame clip, the indexer selecting): the patches equal HF's own bf16, the tower's rows within
  relL2 3e-3 .. 6e-3, every trunk tap within twice HF bf16's own distance under radiance's decisions,
  on libref and libavx at TP1 and libref on two fake ranks (129 comparisons each, 0 fail); on the
  cards `--preset gpu-mini-vis --gpu` (a 144-wide tower of 2 x 72 heads, patch 16, pictures of
  126 and 144 rows, a 3-frame clip, a 2247-token prompt whose indexer selects past 2048) at TP1
  and TP2, 136 comparisons each, 0 fail. `data/kernels_hy4.rkb` carries the vision rows.

Tests: `hyv4flash_arch_test` (the declared graph of the `mini` geometry, each step kind lint clean,
the taps, the refusals; at two and four ranks every weight covered exactly once, each rank's heads,
experts and vocabulary, two exact reductions a layer, every step kind lint clean on every rank)
and, against transformers, the harness of the plugin's work directory (`ref/run_rad.py --preset
mini`, `--tp 2` on fake host ranks; `--preset mini4`, twice mini's heads and experts, at `--tp 4`).

## DFly2, the Hy4-flash drafter

Hy4.1 Flash INT4 files that include **DFly2.1** use a separate FP8 draft head.
The first proposal comes from the anchor row. Each proposal adds a signed INT4
low-rank correction to the draft logits. The seven correction slots allow
one through seven proposals. Set `num-speculative-tokens` explicitly and
look for `'dfly2.1' proposes` in the startup log. An INT4 file converted
without the draft tensors cannot enable them through a setting.
The original Hy4 Flash drafter below uses a different block layout.

The release's `dfly_layers` (`dfly_num_hidden_layers` 5 in the release) are served as a block
drafter (`RAD_DRAFT_BLOCK` "dfly2", `arch/hyv4flash/hyv4flash_dfly.h`; the design is
`kernels/dfly2.md`): one query pass proposes up to five tokens after each committed token, the engine
verifies them with the trunk in one step of `1 + depth` rows, and the output is the trunk's own
(greedy proposals; exact at every temperature under the engine's verify). The draft has no cache
of its own: its layers read the trunk's sparse latent cache (layer `Lkv` of each draft layer) under
the selection the trunk's indexer made at layer `Lidx` (snapshotted, `dfly_sel` turns it into a
table), and write their own rows into that cache past the committed end, where the next trunk step
rewrites them before reading (the rollback gate, below, checks exactly that).

**Enabling it.** Speculation is off unless stated: `probe()` states no draft depth, so
`--num-speculative-tokens auto` keeps it off and `--num-speculative-tokens N` (1 to 5) turns the
drafter on at N proposals (a block of N + 1 rows a sequence). Depth 5 is what the drafter was trained
at; 1 to 4 propose a prefix of the same chain. The container carries the drafter unless
`rad-convert --max-spec 0` left it out. At startup the log says `DFly2 served (depth N, block N+1, ...
greedy proposals | coupled proposals (...), bf16 linears | k of its linears int8)` (in the program's
notes; the engine's own line under coupling is `block drafter 'dfly2' coupled LIVE: N position(s)`) or `DFly2 is declared and not served: <why>`.
Auto depth stays off until a real-weight acceptance has been measured (below, "Costs").

**What it declines** (the container loads, the reason is printed once, speculation falls back to
prompt lookup): `RADIANCE_HY4_DFLY=0` (on purpose; `--spec-ngram` needs it, a declared drafter
refuses `--spec-ngram` otherwise); a depth above 5; a mask token id outside the vocabulary; a
`dfly_context_local_window` above 0; a Lkv / Lidx that is not a sparse layer above 0, a Lkv named
twice, or a `dfly_target_index_topk` other than group_topk x ratio; a library without `dfly_sel`
(libref, libavx and libr4d have it); at more ranks, draft heads, MLP width or correction width that
do not split, or no `all_gather` / `row_topk_merge`; a `dfly.*` weight stored in a form the plugin
cannot read (next paragraph).

**Weights.** The draft's linears (`attn_q_a`, `attn_q_b`, `attn_kv_a`, `attn_gate`, `attn_output`,
`ffn_gate_up`, `ffn_down`, and the fusion's `eh_proj` and the correction's gate, up and down) are read
as stored, as the trunk's are (`Lin`): bf16 as one `gemm_nt`; rotated int8 (`i8*bf16[1x128]/fwht128`),
plain int8 or IQ8R (`i8*u8[1x256]*bf16[1x*]/fwht128`) as an int8 GEMM over the input quantised into a
code pair (`had_quant_act_i8g` then `gemm_nt_q` at i8a8h; the chain's pairs are private and
persistent, because the chain issues one op several times). Any mix is served. The plugin does not
choose the format: the recipe does (`data/recipes/hy4-flash-dfly-i8.recipe`, `hy4-flash-dfly-iq8r.recipe`
are the two this tree tests; the friend's container ships it IQ8R). What stays bf16 or f32 by
construction: `attn_kv_b` (read by `mla_project_kv`; a quantised one declines the drafter, as the
trunk's), the token embedding, the norms and gates, the sinks, the confidence head (declared, not
read). The int8 forms need `K` in whole 128 (256 for IQ8R) groups a rank and rows in 16s; a recipe line
for a weight that does not fit fails the container load, as the trunk's does (the real sizes fit at
TP1, 2 and 4; `kv_a` has 576 rows and is no whole 128-row tile of libr4d's int8 prefill tile, so a
draft pass of more than 64 rows, that is more than ten sequences at depth 5, would run its int8 `kv_a`
on the host: the recipes leave it bf16). The trellis and zero-point forms the trunk reads are not read
by the draft (declined by name).

**Tensor parallelism** (1, 2 or 4 ranks): whole heads a rank in `q_b`, `kv_b`, the gate and the sinks
(rows) and in `attn_output` (columns); the MLP's width evenly (`ffn_gate_up`'s rows of each half,
`ffn_down`'s columns); the correction's `correct_gate` and `correct_up` by their rows and
`correct_down` by its columns, so the chain runs a rank's width and reads a rank's slice; two exact
all-reduces a layer (after the output projection, after the MLP) and one a chain step (the down's
partial sum, before the residual that reads it); `q_a`, `kv_a`, the norms, the fusion and the
embedding replicated, as is the latent
cache. A quantised linear is sliced the same way (its codes and scales), by the same shard spans as
the trunk's. The chain's logits are the trunk head's vocabulary shard: `row_topk` (global ids,
a pair plane), `all_gather`, `row_topk_merge`, so every rank proposes the same tokens (ties to the lower
id in both stages). Taps at TP are rank 0's.

**With the other speculation levers** (GUIDE-BRILLIANCE.md, "SuffixDecoding"; the adaptive window in upstream's guide through 2.4.0, section 4.6):
`--draft-window adaptive` is the core's and applies to any block drafter; `--draft-suffix on` runs
beside DFly2 (a suffix chain is cut to `num-speculative-tokens`, with a warning: the probe states the
depth fixed when the container has the drafter).
DFly2 also serves a short block of 4 rows (3 proposals) at depth 4 and 5, which the core stages per
step under load with `draft-short-from: N` (from N decoding sequences on; off by default for a chain
drafter). The draft is causal, so the short pass is the full one's first rows and the verify is
unchanged.

**Coupled proposals** (`--draft-coupling on`, WP13.8; kernels/dfly2.md §8.2). DFly2 has no candidate
lattice (its predecessor dependence is the correction head plus the lm_head), so the coupled draw is
the serial heads' op, once a chain step: step k widens its merged top-8 shortlist (bf16-rounded
logits, global ids, identical on every rank) to f32 and runs `mtp_couple_propose` (round k + 1 of
`max_rounds` = depth): `Q_k` = the FP64 softmax at temperature 1 of those eight, `x_k ~ Q_k` at the
draw the engine staged for the row (the same on every rank, so TP needs nothing more), `x_k` into
column 0 (the proposal and the next step's predecessor) and `Q_k` into `mtp_couple_state[k][row]`.
The plugin declares the planes the engine binds by name, `mtp_couple_draws [seqs, 8 words]` and
`mtp_couple_state [depth, seqs, 42 words]`. A greedy request (draw mode 0) keeps the argmax, so
greedy text is byte-equal to the uncoupled drafter's. The spechub kernels must be loaded
(`--kernels ...,spechub`, or the default list); without them the drafter is declined by name and the
engine refuses the flag. With coupling on, `--draft-verify traversal` / `block`, `--draft-depth
adaptive` (the verified prefix of the block: draft j while the product of the laws' statistic up to j
is >= `--draft-depth-stop`, `--draft-depth-min` always; `lag` plays no part) and `--draft-depth-load
on` work as for any coupled block drafter (`--draft-depth adaptive` still excludes `--draft-window
adaptive`). Sabotaged and coupled (`RADIANCE_HY4_DFLY_SABOTAGE=1`), the shortlist's ids are replaced by
eight ids next to the mask id before the draw, so the states stay valid laws the target rejects. `--spec-ngram` is refused beside a declared
drafter (`RADIANCE_HY4_DFLY=0` gives prompt lookup alone).

**Long prefills (`prefill-span`, `busy-prefill-chunk`).** The routed block runs one pass over the whole
step (MoeFP8's `rows` is `max-num-batched-tokens`), so a routed pass is `tokens x top_k` rows: 8192 x 16
= 131072 under `max-num-batched-tokens: 8192` (`prefill-span: 4`, `prefill-span-pass: step`, `prefill-span-first: on`).
libr4d's `swiglu_clamped_bf16` and the fused `swiglu_clamped_quant` once refused past 65535 rows and stopped the engine
at a 19.5K-token prompt; they serve up to 2^31 - 1 rows now. Leave `busy-prefill-chunk` at its default (`auto`): on this
model the prefill stager overlaps from a 4097-token step, `auto` never holds a chunk under it, and an explicit
`busy-prefill-chunk: 1088` (Flash-Next's value) is under it, which the startup warns about and which cost -26 % prefill
(every routed layer then reads its pooled experts synchronously). An explicit N must be at least the stager's step
(startup line `prefill staging: ...`, the warning names it; 4160 with a 64-token quantum).

**TP2 recipe (u3 container, two R9700, 210 W; measured 2026-11-22, `work/tp2t1`).** (1) `draft-depth-stop: 0.3`
with `draft-depth: adaptive` (default 0.85 verifies too little for one client; the general-levers
measurement: +11 % code, +22 % thinking text at one client, neutral within 5 % at two to four clients,
kernels/levers-general.md; u3 coupled, T 0.9: one stream 119 -> 135 tok/s, four 264 -> 273, eight 346 -> 343). (1b) The same rule priced at the margin
instead of a threshold: add `draft-depth-load: on` and `draft-depth-load-from: 1` (the load-aware rule from
one drafting sequence; `draft-depth-stop` is then not read). Six seed sets
x two server runs, same prompts and seeds, T 0.9, 210 W, against (1), paired by seed set (`work/g1g5`):

| clients | (1) stop 0.3, tok/s | (1b) from 1, tok/s | paired |
|---|---|---|---|
| 1, code A | 138.3 | 136.8 | -1.1 +- 1.4 % |
| 1, code B | 140.5 | 139.6 | -0.5 +- 2.0 % |
| 1, thinking text | 108.5 | 118.2 | +8.9 +- 1.7 % |
| 2 | 203.7 | 209.0 | +2.6 +- 2.1 % |
| 4 | 278.9 | 285.0 | +2.3 +- 2.4 % |
| 8 | 377.0 | 379.4 | +0.7 +- 1.5 % |

A tie on code at one client, a clear win on thinking text, and no loss at two to eight: it is the
recommendation, and the threshold now follows the row's price (the online table reads 0.136 tok/ms and a
1.2 ms row at one sequence, i.e. a draft is taken above about 0.16 acceptance) instead of a constant tuned
on one container. `draft-depth-explore` (default 20) verifies the whole chain on every 20th such step so
that the acceptance bins the stop rule never visited are learnt; measured with and without it the
difference is inside the scatter (code -1.1 % with, -3.6 % without; thinking +8.9 / +10.2 %), so it stays
on for the sake of the tables. Greedy text is byte-identical across every run (the rule reads laws only).
(1c) `RADIANCE_HY4_DFLY_QTEMP` (default 1.0) divides DFly2's top-8 shortlist by q_temp before the proposal is
drawn (`mtp_couple_propose`'s `q_temp`; the state plane records the Q that was drawn from, so the output
law is the target's for any value: `tests/mtp_rrs_test.cpp` chi-square at 0.6 / 0.8 / 1.5, and
`work/g1g5/chi_qt.py` on the mini dummy, host TP1 / TP2 and cards TP1 / TP2). Sweep {1.0, 0.9, 0.8, 0.6}
at T 0.9, six seed sets, one and eight clients (paired against q_temp 1.0, stop 0.3 / from 1): no value
wins clearly (one client code +0.5 to +4 %, thinking +2 to +8 %, all inside 1 to 2 standard errors; four to
eight clients 0 to -4 %), so the default stays 1.0. A lower q_temp raises the drafts the stop rule
verifies (the walk looks surer) and lowers the acceptance per draft (0.61 -> 0.55 at 0.6). (2) The activation arena is lent to the expert slab and the prefill stager
runs (`shape_probe_ok`; `RADIANCE_HY4_SHAPE_PROBE=0` is the A/B switch): startup lines `activation arena: 256
tokens use ... of 1.33 GiB ... the rest is lent` and `prefill staging: a 521 MiB ring`. Against the same
build with the switch off, sampled T 0.9, code prompts: prefill (8K to 40K tokens) +15 to +25 % (2.85 -> 3.3-3.45
k tok/s no-speculation; 2.7 -> 3.2-3.4 coupled; 2K prompts +7 to +20 %), decode at eight streams +5 % (no speculation) / +12 % (coupled),
expert VRAM hit 0.984 -> 0.990. Placement only: greedy text and logprobs are byte-equal on the real
container (sequential prompts, 9K and 19K prefills included; eight concurrent greedy streams are not
reproducible even with the switch off, so they are not a test). (3) Not recommended on this container:
`max-num-batched-tokens: 4096` with `prefill-span: 2` and `prefill-span-pass: step` gains +3 to +10 % prefill
only from about 16K-token prompts (8K: +/-0; under 8 intervals no span), costs 2 to 5 % decode (the arena
doubles to 2.69 GiB and the stager ring grows to 592 MiB) and changes prefill at tie level (a 19K prompt
differs from token 0 of the logprobs); use it only for a deployment of mostly 16K+ prompts.
(4) `host-pool-mib: 61000` changes nothing: the pinned pool holds the units the cards do not (7848 slots a
rank either way), the mover keeps demote copies (24 GiB d2h in a no-speculation bench) and no "pool holds
everything" mirror mode exists; the larger budget only feeds the KV cache. It needs `ttm.pages_limit` and
the memlock limit above the extra pinned bytes.

**TP2 recipe, decode stalls while a prompt arrives (measured 2026-11-22, `work/sweep`, BetterBench `--workload`, 2 and 4
background streams, 90 s a level, arrivals 2K to 32K every 15 s; u3 coupled, T 0.9, 210 W, `max-num-batched-tokens: 2048`).**
Default (`busy-prefill-chunk: auto`, `prefill-interleave: auto:1`): worst stall 0.76 s (2 streams) / 0.81 s (4), stall p99 0.71 s,
whatever the arrival depth; background decode per stream falls to 47 % (33 vs 70 tok/s at two, 24 vs 48 at four) inside arrival
windows; arrival TTFT at 16K 9.5 / 10.3 s against 3.4 s cold. On this container `auto` floors a shared chunk at 1024 tokens (the
stager's smallest pass, startup line `prefill staging`), not 4097. Cold prefill is the same in every row (3.96K tok/s at 2K,
3.50K at 16K, 2.96K at 64K): the knobs act only while other sequences decode.

| setting | worst stall 2 / 4 streams | stall p99 2 / 4 | bg tok/s per stream in window 2 / 4 | 16K arrival TTFT p50 2 / 4 |
|---|---|---|---|---|
| auto (default) | 762 / 812 ms | 713 / 715 ms | 33.4 / 24.4 | 9.5 / 10.3 s |
| `busy-prefill-chunk: 1024` | 675 / 684 ms | 670 / 676 ms | 36.1 / 23.0 | 15.1 / 14.8 s |
| **`busy-prefill-chunk: 512`** (2 runs) | 455, 445 / 503, 513 ms | 374, 369 / 418, 422 ms | 37.0, 44.0 / 26.7, 26.3 | 16.1, 15.4 / 16.9, 16.7 s |
| `busy-prefill-chunk: 256` | 384 / 444 ms | 270 / 348 ms | 44.9 / 28.0 | 21.6 / 24.6 s |
| `mixed-step-target-ms: 300` (2 runs, before the stager-floor clamp) | 422, 385 / 374, 407 ms | 311, 303 / 317, 332 ms | 39.9, 37.8 / 27.5, 28.0 | 19.8, 20.5 / 25.4, 25.4 s |
| `mixed-step-target-ms: 150` (before the stager-floor clamp) | 406 / 254 ms | 163 / 174 ms | 45.5 / 33.3 | 30.7 / 55.5 s |
| `prefill-interleave: 0` | 712 / 710 ms | 712 / 710 ms | 7.7 / 7.4 | 5.0 / 5.5 s |
| `prefill-interleave: 2` | 717 / 714 ms | 714 / 712 ms | 17.3 / 15.0 | 6.1 / 7.1 s |
| `prefill-interleave: auto:2` | 795 / 716 ms | 706 / 712 ms | 47.4 / 30.7 | 14.3 / 15.7 s |
| `busy-prefill-chunk: 1024` + `auto:2` | 766 / 781 ms | 667 / 681 ms | 41.0 / 28.0 | 21.3 / 23.1 s |

Reading: the stall is the chunk step, and only a smaller chunk (or the learned cap) shortens it; `prefill-interleave` changes
how often decoders get a step between chunks (decode rate in the window, TTFT) but not how long a chunk step blocks them (stall
stays 0.71 s). Recommendation for interactive multi-user serving: `busy-prefill-chunk: 512`, which halves the stall (p99 0.71 to
0.37-0.42 s) for +60 % arrival TTFT and no change in cold prefill; it is below the stager's 1024-token step, so startup warns
and a chunk that is held back reads its routed experts synchronously (the arrival prefills slower, not the idle server).
`mixed-step-target-ms: 300` gave the same stall (0.39-0.42 s) without the warning but 2.5x TTFT; 150 and 256 buy a further
0.1-0.2 s for 2-5x TTFT and are not recommended. Both mixed-step rows predate the stager floor: the learned cap pushed its
chunks under the 1024-row step there, where the routed experts are read synchronously. The scheduler now never sizes a mixed
chunk under the stager floor (one quantum when the model arms no stager), missing a target shorter than one floor-sized step
rather than breaking the floor, so this knob now runs between the `busy-prefill-chunk: 1024` row and `auto`, and both rows are
superseded by the ones below. Keep `auto` for a server whose arrivals matter more than the decoders' cadence
(batch or agent traffic): there is no setting below about 0.37 s of stall in this sweep, and nothing here changes a greedy
token. Prefix cache and KV pool are unchanged (configuration only).

**The two mixed-step rows re-taken after the stager floor (2026-11-23, `local` lane, TP2, u3, 210 W, on `e714c086`).**
BetterBench's `work/sweep` is not in this tree, so the rows above cannot be re-run here; these are `scripts/backlog/probe.py`'s
phases `c1,c8,pf6,pf20,stall1,stall4` at `RADIANCE_LOG_STEPS=1`, whose arrival is a 5.7K prompt behind 1 and 4 decoders (the
phase starts with the decoders on and sends the prompt 1.5 s in), one to three runs a side, alternating, one server a run:

    scripts/backlog/lane.sh local 'scripts/backlog/run.sh <tag> <cfg> c1,c8,pf6,pf20,stall1,stall4 RADIANCE_LOG_STEPS=1'

with `<cfg>` = `scripts/backlog/nospec.yaml`, or that file with `mixed-step-target-ms: 150` / `: 300` (or
`busy-prefill-chunk: 512` / `: 1024`) added. `before` is the tree with the item reverted, `after` is HEAD; the two are the
same server otherwise, so the difference is the clamp. The tree is the one the change lands on, after the mixed step is
issued ahead (`#11`), which is why even `auto`'s three chunks begin with a 1984-row one. The machine drifts between windows --
the flag-off row below, taken by both binaries in the same code path, spreads 2.40-2.85 s -- so the arms of one window are
compared with each other, and within a window the two arms' decode and cold prefill agree to 1-8 %.

| setting | arrival TTFT 1 / 4 decoders | worst stall 1 / 4 | the arrival's mixed chunks | prefill ms a token |
|---|---|---|---|---|
| `auto` (flag off; 1 run a side) | 2.40, 2.85 / 2.42, 2.48 s | 0.60, 0.78 / 0.58, 0.60 s | 3 x 1728-1984 | 0.42-0.50 |
| `busy-prefill-chunk: 1024` (2 runs) | 3.70, 3.80 / 3.67, 3.74 s | 0.38 / 0.39-0.41 s | 6 x 704-1024 | 0.65-0.67 |
| `busy-prefill-chunk: 512` (2 runs) | 5.24, 5.83 / 4.83, 5.02 s | 0.25, 0.38 / 0.27 s | 12 x 192-512 | 0.92-1.02 |
| `mixed-step-target-ms: 300`, before | 4.62, 4.78 / 4.90, 5.36 s | 0.42-0.44 / 0.30 s | 9 x 112-1984, then 192-624 | 0.81-0.84 |
| `mixed-step-target-ms: 300`, after | 3.41, 3.41 / 3.79, 3.95 s | 0.44 / 0.41 s | 5 x 704-1984 | 0.60 |
| `mixed-step-target-ms: 150`, before | 6.62, 8.87, 6.25 / 6.79, 7.73, 6.77 s | 0.44-0.75 / 0.18-0.19 s | 20-28 x 64-1984 | 1.10-1.56 |
| `mixed-step-target-ms: 150`, after | 3.47, 3.51, 3.35 / 3.79, 3.96, 3.73 s | 0.44-0.50 / 0.39-0.42 s | 5 x 704-1984 | 0.59-0.62 |

Reading: under the floor the learned cap went to 112-624 rows a chunk at 300 ms and 64-256 at 150 ms -- under even the
explicit 512-row one, once the 1984-row chunk the stager issues ahead of the decoders is spent -- so the arrival was cut into
20-28 steps and paid 1.10-1.56 ms a token against 0.59-0.62 at the floor. The clamp moves the knob onto the 1024-row row:
5 chunks of 704-1984 and then 704-1024, 0.60 ms a token, 3.44 / 3.83 s at 150 ms and 3.41 / 3.87 s at 300 ms against
7.25 / 7.10 and 4.70 / 5.13 before (-52 % and -27 % at one decoder, -46 % and -25 % at four); the explicit
`busy-prefill-chunk: 1024` row is 3.75 / 3.71 s, the 0.3 s being the ahead chunk a target in milliseconds cannot shrink.
The stall that buys is the floor's: at four decoders 0.19 to 0.41 s at 150 ms and 0.30 to 0.41 s at 300 ms, and at one
decoder its mean of 0.55 s over the three before-runs becomes 0.46 s, because the worst gap is now the 1984-row chunk both
arms pay. That is less stall than `auto`'s 0.58-0.78 s for 1.0-1.4 s more arrival: the flag moves along the same frontier as
`busy-prefill-chunk`, a little stall for a lot of arrival, instead of buying stall with a slower one. Nothing else moved in
either arm: decode 70.8-71.9 tok/s at one stream and 281-308 at eight (one after-run of the 300 arm, in a window whose cold
prefill reads 2.02 s, gave 60.6), cold prefill 1.93-2.02 s at 6.7K and 7.05-7.19 s at 24.9K, the decoders' typical gap
12.9-13.0 / 18.2-18.5 ms.

`checkpoint-interval` sits under every row of this sweep and costs nothing: the rows above were taken at the default 2048
interval under a 2048-token batch, where an arrival's chunk stops a quantum short of the interval boundary and every
interval runs a second, 16-64-row step that carries the checkpoint and arms an interleave run of its own. Set the interval
a quantum under the batch (`checkpoint-interval: 1984` under `max-num-batched-tokens: 2048`) and the chunk fills the interval:
on the `iks-A` lane (TP2, u3, 210 W, `scripts/backlog/nospec.yaml` and the same file with the line removed, a 5.7K arrival
three times on each side) arrival TTFT fell from 2.63 to 2.20 s at one decoder (-16 %) and from 2.75 to 2.41 s at four
(-12 %); the decoders' typical gap (13.3 / 18.3 ms), the worst stall (573 / 594 to 563 / 583 ms), the cold prefill (0.65 to
0.67 s at 2.4K, 7.17 to 7.14 s at 24.9K) and decode (72.4 tok/s, 13.58 ms a step) are unchanged, and
`RADIANCE_LOG_STEPS=1` shows `MIXED 1985 | MIXED 1985 | MIXED 1729` an interval where it showed `MIXED 2033 | MIXED 17 |
MIXED 2033 | MIXED 17 | MIXED 1601`. It composes with the rows here rather than replacing them:
`busy-prefill-chunk: 512` halves the chunk step (worst gap 563 to 246 ms) at a much slower arrival (2.96 to 5.55 s in that
sweep), and its 512-token chunks already land on the 2048 boundary, so the interval makes no difference there
(5.55 to 5.28 s at one, 5.01 to 5.06 s at four, one run each). A smaller chunk removes a share of the stall; the interval
removes the second step. The chunks are then a quantum shorter than 2048 rows, so a long prompt's answer can differ the
way it does between any two chunk sizes -- measured against the 2048-chunk baseline as far as `max-num-batched-tokens: 1984`
moves it, with a prompt that is one chunk either way bit-identical; no dtype, kernel or accumulation changes.


**Losslessness** is the gate, since a draft can never change the text: (1) `hyv4flash_arch_test`
(the declared graph at one, two and four ranks, lint clean on every step kind, the query pass touching
no trunk state, the refusals above, quantised linears at TP1 and TP2); (2) greedy ids and logprobs
byte-equal drafter off against on at depths 5, 3 and 1 and with every proposal sabotaged
(`RADIANCE_HY4_DFLY_SABOTAGE=1`: proposals = the mask id, so nearly every draft is rejected): on
`mini4-dfly` at TP1 and TP2 fake ranks on the host, on `gpu-mini` at TP1 and TP2 on the cards, one and
several streams (the multi-stream caveat is the trunk's batch-dependent GEMMs, notes/wp13-7); (3)
`tools/hy4flash_rollback_gate.py --gpu` modes `dfly` and `dfly-sabotage` (rejections at every group
boundary and past 2048); (4) parity of every draft tensor against `ref/dfly_ref.py` (the vLLM port)
conditioned on radiance's own trunk taps; (5) the kbench rows (`data/kernels_hy4.rkb`: `dfly_sel`,
`row_topk`, `mla_attn_sel_sink` at 514 blocks).

**Costs** (gpu-mini, one request, decode ms a token, bf16 linears; the real-size ratio is not
measured): a plain step 1.10 ms (TP1) / 0.89 ms (TP2); a depth-5 step with every draft rejected 1.68 /
1.47 ms; the draft pass is 0.36 to 0.42 ms at TP1 (33 to 37 % of a plain step), 0.40 to 0.47 ms at TP2
(45 to 50 %), 129 / 141 dispatches, launch-bound (33 % idle); the five extra verify rows 0.21 to
0.32 ms. At depth 5 a step must therefore gain 0.52 to 0.72 tokens (about 1.6 to 1.7 tokens a step) to
break even, at depth 1 more than 27 to 31 % acceptance at position 1. The distilled dummy drafter
accepts about 1 %, so it only shows the cost; the acceptance that decides is the real weights' (the
friend's container measured 54 % when rewriting code and 93 % when copying). Int8 draft linears (WP13.9, the same harness, p511, 128 tokens, median of three; the draft pass is a
depth-5 step with every draft rejected minus the six-row verify step): TP1 bf16 0.39 ms, rotated int8 0.45
ms, IQ8R 0.37 ms; TP2 bf16 0.29 ms, int8 0.36 ms, IQ8R 0.28 ms. At gpu-mini's sizes (hidden 512, MLP 192) the
pass is launch-bound and its weights are small, so int8 buys nothing and costs a quantiser launch before each
GEMM (23 more launches); what it is for is the real size, where the draft's linears are about a billion
weights a pass (five layers of 150 M, the fusion, five corrections of 47 M: about 2 GB in bf16, half of it
in int8; the friend measured them as 11 % of a decode step). That gain is arithmetic, not measured here:
dummy weights cannot show it.

## Converting

```sh
python3 data/hy4flash_engram_tables.py <Hy4-flash checkpoint> engram-tables.safetensors
rad-convert <Hy4-flash checkpoint> --add engram-tables.safetensors \
    --recipe data/recipes/hy4-flash-w4nl64-rtn.recipe -o hy4-flash-w4nl64.rad
rad-info -v hy4-flash-w4nl64.rad
```

| recipe | routed experts | Engram tables | the rest | container |
|---|---|---|---|---|
| none | bf16, 277 GiB | bf16, 118 GiB | bf16 | 410.3 GiB |
| `hy4-flash-bf16.recipe` | bf16 | E4M3 rows at a bf16 scale each, 60.2 GiB | bf16 | 352.5 GiB |
| `hy4-flash-bf16-f32.recipe` | bf16 | E4M3 rows at an f32 scale each, `divide=1`: the port's f32 round trip code for code, 61.5 GiB | bf16 | |
| `hy4-flash-w4nl64-rtn.recipe` | the `w4nl` codebook at an E4M3 scale a 64 of K, rotated, round to nearest: 71.3 GiB | as above | bf16 | 147.1 GiB |
| `hy4-flash-w4nl64-gptq.recipe` | the same form, GPTQ against `CALIB=<grams dir>` ([Calibrating](#calibrating-hy4-flash)) | as above | bf16 | 147.1 GiB |
| `hy4-flash-w5nl64-rtn.recipe`, `hy4-flash-w6nl64-rtn.recipe` | the `w5nl` / `w6nl` codebook at an E4M3 scale a 64 of K, rotated | as above | bf16 | |
| `hy4-flash-i8.recipe` | rotated int8 | as above | trunk linears rotated int8, lm_head int8; kv_b, indexer, router, iHC, norms, Engram projections, embedding bf16 | |
| `hy4-flash-iqr-gptq.recipe` | gate_up the u4 IQR trellis, down `w6nl64`, GPTQ | as above | wide trunk projections the u5 trellis, the narrow ones and kv_a rotated int8, lm_head int8, GPTQ | |

The sizes are `rad-convert --plan-only`'s over the release's 1964 tensors (43753 declared weights,
41984 of them expert projections), which is how the name map was checked against the release: its
safetensors headers and config, without the 440 GB of data. No Hy4-flash weight has been through a
quantiser yet, so neither recipe has an error report or a quality number.

For whoever quantises it: [HY4FLASH-QUANT.md](HY4FLASH-QUANT.md) (what to run, the KL reference from HF logits,
`tools/hy4flash_ready.py`, known limits).

Chat: `rad-convert` bakes the release's `tokenizer.json` (120832 tokens, bos 120000, eos 120025 =
`<｜hy_end:opensource｜>`) and `chat_template.jinja` from the checkpoint directory. Every marker has
the suffix `:opensource`. The template takes `reasoning_effort` `no_think` or `high` (default `high`)
and throws on anything else, `max` and `None` included; it has no `enable_thinking`, so the server
maps thinking off onto `no_think` (GUIDE-BRILLIANCE.md, "Reasoning effort words"). The generation prompt ends in
`<think:opensource>` for `high` and `<think:opensource></think:opensource>` for `no_think`. The plugin
exports `rad_arch_chat_format` (`arch/hyv4flash/chat.h`): a reply is
`[<think>REASONING</think>]CONTENT[<tool_calls><tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>...</tool_calls>]`,
every tag with the `:opensource` suffix, no newlines, a non-string argument as JSON; the grammar is
lazy on `<tool_calls:opensource>`. Tests: `hyv4flash_chat_test`, the `hy4flash` rows of `chat_test`
(golden renders by transformers, `tests/mkchatgolden.py`) and, with `RAD_TEST_HY4_TOKENIZER_DIR`
set to a directory holding the release's two files, `hyv4flash_convert_test`.

`--max-spec 0` leaves the drafter out; the tower is declared whenever the config has one. The
checkpoint is larger than most disks hold twice, and `--defer` / `--in-place` convert it a piece at
a time (TOOLS.md).

What a recipe may write is bounded by what will read it. With no op declared, no kernel's layout
hook checks a planned encoding: the quantiser and the core's decoder accept any grid libquant
writes, and a container can hold a form nothing in this tree serves. The forms the tree's blocks
read for the same roles are the safe choices: for routed experts the ones `MoeFP8` takes
(`docs/MOE-W4.md`, `docs/IQR.md`; both K here are 1536, twelve whole 128 blocks), for the block
linears rotated int8 (`i8*bf16[1x128]/fwht128`) or bf16. Calibrated quantisers (`gptq`, `awq`,
`autoround` with `calib=`) read the Grams of a calibration run ([Calibrating](#calibrating-hy4-flash)
below); a recipe without `calib=` is uncalibrated, or weighted by an `--imatrix`.

## Calibrating Hy4-flash

A calibration run serves nothing: `--calib-corpus` pushes a JSONL corpus (`{"prompt": ...}` a line,
the KL mode's) through prefill once, every token counted once (prefix cache and speculation are off
in this mode), and writes the Gram `H = sum x x^T` of every linear's input into `--calib-dir`. Two
taps fill the directory in one run:

| tap | records | files in DIR |
|---|---|---|
| `CalibFull` (`hyv4flash_calib.h`) | the trunk: one Gram a distinct input | `<site>.safetensors` (below), `hessian_upper` f32 |
| `MoeFP8`'s own | the latent experts | `gram.r0.blk.L.ffn_gate_up_exps.bin` (pooled), `gram.r0.blk.L.ffn_down_exps.bin` (pooled) and `gram.r0.blk.L.ffn_down_exps.E.bin` (one a expert), RADGRAM2 |

The trunk sites (layer `l`; K the input's width; `linears` the declared weight stems that read it,
which is what the file's metadata lists):

| site `blk.l.<s>.input` | K | the input | linears |
|---|---|---|---|
| `attn_q_a` | 3072 | the attention norm's output | `attn_q_a attn_kv_a attn_gate`, on the 12 sparse layers also `index_key index_head` |
| `attn_q_b` | 1024 | the normed q_a | `attn_q_nope attn_q_rope`, sparse: also `index_query_nope index_query_rope` |
| `attn_kv_b` | 512 | the normed latent | `attn_kv_b` (stays bf16; recorded all the same) |
| `attn_output` | 8192 sparse, 16384 sliding | the gated attention output | `attn_output` |
| `ffn_gate_up`, `ffn_down` (layer 0) | 3072, 13824 | the MLP's input, its activation | `ffn_gate_up`, `ffn_down` |
| `ffn_latent_in` | 3072 | the feed-forward norm's output | `ffn_latent_in ffn_gate_up_shexp` |
| `ffn_down_shexp` | 1536 | the shared expert's activation | `ffn_down_shexp` |
| `ffn_latent_out` | 1536 | the routed sum in the latent | `ffn_latent_out` |
| `engram_key` (layers 1, 11, 21, 31) | 1536 | the normed Engram rows | `engram_key engram_value` |
| `output` (no `blk.l.`) | 3072 | the final norm's output | `output` |

The router, the norms, the hyper-connection and indexer-pooling parameters and the sinks are not
linears a recipe quantises and have no site.

**How a recipe finds a Gram.** libquant reads `gram.r<rank>.<the weight's own stem>.bin` (RADGRAM2,
`libquant/lq_hess.cpp`): `blk.7.attn_q_nope.weight` looks for `gram.r0.blk.7.attn_q_nope.bin`, a
routed expert `blk.7.ffn_down_exps.123.weight` for `...ffn_down_exps.123.bin`, else the pooled
`...ffn_down_exps.bin` (the expert's own is used from 4 x K rows of that expert). It never reads
the `linears` list and never reads safetensors. The trunk's files are safetensors, so
`tools/calib_st2gram.py` writes the RADGRAM2 file for every stem in each site's `linears` (one copy,
hard-linked under the other names, domain 0: libquant rotates a Gram into the recipe's grid itself).
The experts' files are already RADGRAM2 and are read as they are. A weight with no file is rounded
to nearest and the converter says `no calibration for '<name>'`.

### The run

Flags are YAML keys (`radiance` reads only a YAML file, TOOLS.md "Built-In Engine Modes"); `rad-yaml`
writes one from command-line flags. The commands below are the ones run on the `mini` checkpoint
(host, `libref`; `mini` at one rank, `mini4` at four fake ranks with `RADIANCE_HOST_DEVICES=4`); the paths are the friend's.

```sh
# 1. a bf16 container (tables for the Engram hash constants first). The experts stay bf16: the
#    experts' tap runs on bf16 experts, and the Grams then belong to the checkpoint's own
#    activations, which any recipe's grid is fitted against (docs/MOE-W4.md)
python3 data/hy4flash_engram_tables.py <ckpt> engram-tables.safetensors
rad-convert <ckpt> --add engram-tables.safetensors --recipe data/recipes/hy4-flash-bf16.recipe \
    -o hy4-bf16.rad
# 2. record. --calib-dir and --calib-layers reach the experts' tap by themselves (the plugin sets
#    RADIANCE_CALIB_DIR / _TOKENS / _LAYERS from them; a RADIANCE_CALIB_DIR naming another
#    directory is refused). The corpus's token count is read by the engine.
mkdir grams
rad-yaml --model hy4-bf16.rad --tp 4 --max-model-len 8192 --max-num-batched-tokens 8192 --max-num-seqs 4 \
    --no-prefix-cache --calib-corpus corpus.jsonl --calib-dir grams [--calib-layers 0:14] > calib.yaml
radiance --config calib.yaml
#    ... radiance: calibration: rank 0 wrote N Hessian(s) of layers 0:42 after T rows to grams
# 3. the trunk's safetensors to RADGRAM2 under every weight stem (the experts' files stay)
python3 tools/calib_st2gram.py grams
# 4. quantise against them
CALIB=$PWD/grams rad-convert <ckpt> --add engram-tables.safetensors \
    --recipe data/recipes/hy4-flash-w4nl64-gptq.recipe -o hy4-q.rad
# 5. KL against the bf16 container (TOOLS.md "Built-In Engine Modes", `kld-record` / `kld-eval`): record once, score each candidate
rad-yaml --model hy4-bf16.rad ... --kld-record ref/ --kld-corpus heldout.jsonl > ref.yaml
rad-yaml --model hy4-q.rad    ... --kld-ref ref/ --kld-out kl.json > cand.yaml
```

Notes that are not in the commands:

- **Layer windows.** The host holds every recorded Gram until the corpus is through: about 0.2 GB a
  sparse layer and 0.6 GB a sliding layer (the o_proj input is 16384 wide), plus 2.4 GB a MoE layer
  for the 512 experts' down Grams. Run several times over the same corpus with `--calib-layers
  0:14`, `14:28`, `28:42`; each writes only its layers' files into the same directory, and the run
  ending at layer 42 also writes `output`. The device holds an f32 `kmax x kmax` scratch (1 GB) and
  two pinned host squares of the same size.
- **The corpus** has to look like the traffic the quantised model will serve (code-heavy prompts,
  for this deployment), at least a million tokens for the trunk (MOE-W4.md); score on a different
  slice. A document is a sequence: Engram history and positions restart at each.
- **Ranks.** Run at the rank count you will serve (`--tp 4`, whole experts a rank: calibration
  forces them). The attention output's, the dense layer-0 down's and the shared down's inputs are
  split by columns and gathered to the whole row before the Gram; `ffn_latent_out`'s input (each
  rank holds the sum of its own experts) is reduced first; one rank (layer mod ranks) records each
  layer. The experts' files are per rank (`gram.r<rank>...`, each rank its own experts' per-expert
  Grams, the pooled ones summed by libquant). Verified on `mini4` at TP4 with fake host ranks
  (`RADIANCE_HOST_DEVICES=4`, `--tp 4`) against TP1: trunk Grams agree to 2% relative Frobenius on
  prompts without router near-ties (bf16 partial sums; a flipped expert pick moves a deeper layer's
  Gram by more), and `rad-convert` with the gptq recipe finds every file. `--tp` 1, 2 and 4 are
  the ranks the plugin serves.
- **The boot container.** Calibrating `hy4-flash-w4nl64-rtn.recipe`'s container works too (run on
  `mini`): the experts' tap then reads the rotated E4M3 codes the routed GEMMs contract, the Grams
  are in that domain, and libquant reads them as such; the trunk's taps read the bf16 planes either
  way. The bf16 container's Grams are the checkpoint's own activations, the better default.
- **Trunk lines.** A recipe's trunk `gptq` lines (`hy4-flash-i8.recipe` with `gptq ... calib=$CALIB`,
  `hy4-flash-iqr-gptq.recipe`) find their Grams under the weight stems of the table above; run on
  `mini` (every trunk linear and expert projection found its file, the container serves).
- **Accuracy of the Grams.** On `mini`, the Grams equal `X^T X` of the plugin's own debug taps
  (`RADIANCE_HY4_TAPS=1`, `RADIANCE_DUMP_BUF`) at TP1 to 2e-8 (f32 accumulation), and `X^T X` of the
  transformers f32 activations to 0.3% to 1.6% relative Frobenius (bf16 rounding of the activations
  themselves, within the layers' parity budget).
- **On the cards** the same run takes a few seconds on gpu-mini (TP1, `--kernels libr4d,libavx`,
  6 x 1024 tokens: 29 Hessians of 4 layers in 3.6 s wall), and `hy4-flash-iqr-gptq.recipe` converts
  against those Grams (see "gpu-mini on the cards" below).

Tests: `hyv4flash_calib_test` (the site table against the declared weights, `--calib-layers`, the
environment mapping, one Gram a site per step, `calib_st2gram.py`'s output).

## Quantised Hy4-flash

What a container's encodings make of the served graph. Each weight is read at the
encoding it is stored in; nothing is chosen by a flag.

| weights | forms | read by |
|---|---|---|
| routed experts (K 1536 both) | `w4nl64a8h`, `w5nl64a8h`, `w6nl64a8h` (the codebooks at E4M3 scales a 64 of K under 2^-13, rotated) | `MoeFP8` on the rotated E4M3 arm: the latent's codes by `had_quant_act_fp8`, the clamped product's by `swiglu_clamped` then `had_quant_act_fp8` |
| | rotated int8 (`i8*bf16[1x128]/fwht128`), the IQR trellis (`trellis:...scale=f32[1x*],scale.col`), `w4nl64` beside them | `MoeFP8` on the rotated int8 arm: `had_quant_act_i8g` for both inputs; a `w5nl64` / `w6nl64` down behind a trellis gate_up reads the clamped product's rotated E4M3 pair |
| | bf16 | `moe_gemm`, whole experts a rank |
| trunk linears (`attn_q_a`, `attn_q_nope`, `attn_q_rope`, `attn_kv_a`, `attn_gate`, `attn_output`, layer 0's `ffn_gate_up` / `ffn_down`, the shared expert, `ffn_latent_in` / `ffn_latent_out`, the indexer's) | bf16; int8 rotated or not, IQ8R; the forms the i8a8h GEMM decodes (the IQR trellis such as u5, rotated u4 / u5 with a zero point) | `Lin` (`hyv4flash_common.h`): `LinearFP8` at the weight's own encoding; an int8 one quantises its input from the bf16 plane (`had_quant_act_i8g` / `quant_act_i8g`) into the rank's code pair of that width, right before its GEMM |
| DFly2's linears (`dfly.blk.<i>.attn_q_a`, `attn_q_b`, `attn_kv_a`, `attn_gate`, `attn_output`, `ffn_gate_up`, `ffn_down`; `dfly.fusion`, `dfly.correct_gate` / `_up` / `_down`) | bf16; int8 rotated or not, IQ8R (the trellis and zero-point forms are not read here) | `Lin`, as the trunk's, with the chain's code pairs private; sliced at TP (WP13.9) |
| `output.weight` | bf16, int8 (unrotated) | `logits_gemm` at the codes' dtype |
| Engram table | bf16 (the E4M3 round trip at run time, `quant_act_fp8` multiplying by 1/scale), E4M3 rows at a bf16 or f32 scale a row | `embed_lookup_q` |
| kv_b, router, iHC, sinks, norms, pooling, Engram projections, `token_embd` (the draft's `kv_b` and embedding too) | as shipped | refused by name when a recipe touched them (a draft one declines the drafter) |

The clamp: every layer clamps the routed SwiGLU (gate <= 10, |up| <= 10). The clamped product is
written in bf16 and quantised after it (clamp, then quantise), at one launch more than the unclamped
fused quantiser, in every form. At two and four ranks quantised experts are a slice of every
expert's width (768 / 384), bf16 experts and calibration runs whole experts a rank. The IQR trellis
(experts and trunk) is decoded by libr4d alone: such a container serves on the cards, not on the
host. libavx has no `w6nl64a8h` row: a `w6nl64` container serves on the host through libref.

Measured on the harness's random-weight minis (host, `libref`; KL of the logits against the bf16
container with the same Engram rows, `--kld-record` / `--kld-ref`, the six prompts of
`ref/prompts.json`, 180 positions; RTN unless noted; `mini4q` is `mini4` at widths the forms take
on four ranks: an expert 512 wide, dense ff 1024, q_lora and v 128):

| container | mini TP1 | mini6 TP1 | mini4q TP1 / TP2 / TP4 |
|---|---|---|---|
| experts `w4nl64` | 1.1e-2 / 0.86 | 4.4e-2 / 0.69 | 1.5e-2 / 0.84, 1.5e-2 / 0.87, 1.5e-2 / 0.84 |
| experts `w5nl64` | 4.2e-3 / 0.91 | 1.4e-2 / 0.84 | 4.9e-3 / 0.91, 4.8e-3 / 0.90, 4.8e-3 / 0.90 |
| experts `w6nl64` | 1.8e-3 / 0.91 | 6.4e-3 / 0.83 | 2.3e-3 / 0.93, 2.4e-3 / 0.94, 2.5e-3 / 0.97 |
| experts int8 | 1.6e-4 / 0.99 | 6.8e-4 / 0.96 | 1.9e-4 / 0.99, 2.3e-4 / 0.99, 2.1e-4 / 0.98 |
| trunk int8 + int8 head | 1.1e-3 / 0.87 | 3.5e-2 / 0.73 | 1.8e-3 / 0.87, 1.6e-3 / 0.90, 1.5e-3 / 0.92 |
| everything int8 (`hy4-flash-i8.recipe`'s form) | | | 1.9e-3 / 0.89, 1.7e-3 / 0.89, 1.7e-3 / 0.93 |
| trunk int8 + head + `w4nl64` experts | 1.3e-2 / 0.86 | 9.8e-2 / 0.58 | 1.9e-2 / 0.83, 1.9e-2 / 0.84, 1.8e-2 / 0.83 |
| the same, GPTQ against the `mini` Grams (186 tokens) | 5.5e-3 / 0.83 | | |

(median KL in nats / top-1 agreement.) The median follows the bits; the mean and the tails do not:
on these random weights the indexer's scores tie exactly and the router's are near ties (WP3, WP7),
and a perturbation as small as int8 rounding in the layers before them flips a selection, which
moves every later position of that prompt (the `indexer` prompt and, on `mini6` with its five
sparse layers, every prompt past the dense limit). bf16 against itself is 2.7e-7. No real weight
has been through any of these recipes.

## gpu-mini on the cards

`gpu-mini` (the harness's preset: the real per-head attention, latent, window, indexer and Engram
geometry at n 512, four layers) runs end to end on the two R9700 with `--kernels libr4d,libavx`, no
reference kernel, at TP1 and TP2 (the harness's `--gpu`; `data/kernels_hy4.rkb` holds the ops at
the real stream width and the TP2 / TP4 head shares for `rad-kbench`). Against HF f32 conditioned on
radiance's own indexer and router choices (ref/README.md, WP4's tolerances), all seven prompts
(511 to 3000 tokens, `oov_pad`):

| | TP1 | TP2 |
|---|---|---|
| one-shot prefill (non-absorbed below the dense limit) | 275 comparisons, 0 FAIL; logits KL 1.9e-4 to 2.2e-4, tie-aware top-1 1.0 | 275, 0 FAIL; KL 2.1e-4 to 2.3e-4 |
| chunked prefill (512, the chunks after the first absorbed) | 275, 0 FAIL | 275, 0 FAIL |
| prefill then 32 greedy decode steps | 282, 0 FAIL; greedy tokens = HF argmax but where HF's margin is under 0.004 nats | 282, 0 FAIL (misses under 0.03 nats) |
| prefill forced absorbed (`RADIANCE_HY4_PREFILL=absorbed`) | 268, 0 FAIL | |

Each tensor sits at 0.7 to 0.9 x HF's own bf16-vs-f32 distance, the same as the host's libref run
of gpu-mini (also 275 / 0 FAIL); libr4d against libref directly is two independent bf16 roundings
(layer 0: `attn_out` 2.7e-3, `mlp_out` 6.7e-3 relative L2, 0.3 to 0.65 of the bf16 floor), and from
the first MoE layer on 1 to 5 % of router rows flip on these random weights' near ties, which then
dominate. The absorbed and non-absorbed prefill agree to 4.7e-3 at layer 0's `attn_out`.
A verify of up to 8 rows (`--spec-ngram 7 --debug-draft-oracle`, drafts accepted and rejected at
every depth) gives the plain greedy run's text and logprobs bit for bit at TP1 and TP2.

Quantised containers on the cards (KL of the logits against the bf16 container with the same E4M3
Engram rows, the seven prompts, 9230 positions; mean / median KL in nats, top-1):

| container | TP1 | TP2 |
|---|---|---|
| `hy4-flash-w4nl64-rtn` | 5.4e-2 / 2.4e-2, 0.75 | 5.4e-2 / 2.4e-2, 0.75 |
| `hy4-flash-w5nl64-rtn` | 2.7e-2 / 7.6e-3, 0.84 | |
| `hy4-flash-w6nl64-rtn` | 1.8e-2 / 3.7e-3, 0.88 | 1.7e-2 / 3.7e-3, 0.88 |
| `hy4-flash-i8` | 2.2e-2 / 1.9e-3, 0.90 | 2.2e-2 / 1.9e-3, 0.90 |
| `hy4-flash-iqr-gptq` (Grams of a TP1 calibration run on the cards, 6 x 1024 tokens) | 6.4e-2 / 1.9e-2, 0.75 | 6.4e-2 / 1.9e-2, 0.75 |

TP2 against TP1 of the same container (median KL, top-1): bf16 2.6e-4 / 0.96, `i8` 1.1e-3 / 0.92,
`w6nl64-rtn` 2.4e-3 / 0.90, `iqr-gptq` 1.9e-3 / 0.90. The IQR container first gave 1.9e-2 / 0.77
here: its shared expert's gate_up ([256 | 256] rows) had 256-row trellis runs, and a TP2 rank takes 128
rows of each part, so the rank decoded half a run as a whole one (the first three rows of every cut
took their states from the wrong codes). The loader now refuses a shard that cuts a trellis run, and
the recipe runs the gate_ups' trellis over 128 rows (also what Hy4-flash needs at TP4); the IQR row
above is that container (its gate_ups re-quantised, everything else reused).
The host (libavx, TP1) gives the same for the forms it reads: `w4nl64-rtn` 5.3e-2 / 2.4e-2, 0.75;
`i8` 2.2e-2 / 1.9e-3, 0.90. The IQR trellis has no host kernel.

## What serving needs

Blocks of this tree cover the shape of most of it: `MoeFP8` with `router_k` runs a routed arm in a
latent (as `nemotronh` does), `ManifoldConn` is a four-stream connection with a mixing matrix this
model lacks, `GlmMla` and `GlmIndexer` are a sparse MLA behind a pooled indexer, and
`PleLayer` is a hashed n-gram table read on the host. None is this model's arithmetic as it
stands. New: the indexer's gated f32 pooling with M-RoPE on the pooled keys, the Engram's
per-stream gate, the sliding MLA with sinks and a value-wide gate, 3-D M-RoPE positions and the
newline tokens in `core/mm`, the tower, and DFly2, whose forward is in the serving engines (vLLM,
SGLang), not in the transformers port.
