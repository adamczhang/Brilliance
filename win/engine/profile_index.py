"""Names and capabilities of shipped presets.

The YAML stem is a permanent storage key for settings, receipts and relative
paths. Only the identifiers in this table participate in alias resolution.
The runtime never imports modules from a selected installation.
"""
from functools import lru_cache
from pathlib import Path
import re

# Storage key -> model, format, target, distinguishing features, default
# expert policy, opt-in siblings. Hardware denotes the target layout. A
# capped run on a larger device does not certify the target hardware.
_FAMILIES = {
    'deepseek41-2card': ('DeepSeek 4.1 Flash 1214', 'u2fast', '2x32g', 'ppc', 'stream-dynamic', 'disk'),
    'deepseek41-2card-oneproc': ('DeepSeek 4.1 Flash 1214', 'u2fast', '2x32g', 'oneproc', 'stream-dynamic', ''),
    'deepseek41-2card-pearcenator': ('DeepSeek 4.1 Flash 1214', 'u2fast', '2x32g', 'pearcenator-ppc', 'stream-dynamic', ''),
    'deepseek41-2card-wave4': ('DeepSeek 4.1 Flash 1214', 'u2fast', '2x32g', 'wave4-ppc', 'stream-dynamic', ''),
    'deepseek41-4card-bakon3': ('DeepSeek 4.1 Flash 1214', 'mxfp4', '4x32g', 'bakon3', 'stream-dynamic', ''),
    'deepseek41-4card-heat36': ('DeepSeek 4.1 Flash 1214', 'u2fast', '4x32g', 'heat36', 'pinned-dynamic', 'disk stream'),
    'deepseek41-4card-pearcenator': ('DeepSeek 4.1 Flash 1214', 'u2fast', '4x32g', 'pearcenator', 'pinned-dynamic', 'stream'),
    'deepseek41-4card-pearcenator-v2': ('DeepSeek 4.1 Flash 1214', 'iqr-v4-1p83', '4x32g', 'pearcenator-v2-ppc', 'pinned-dynamic', 'disk disk-fixed pinned-fixed stream stream-fixed'),
    'deepseek41-4card-pearcenator-v2-equal': ('DeepSeek 4.1 Flash 1214', 'iqr-v4-1p83', '4x32g', 'pearcenator-v2-equal-ppc', 'pinned-dynamic', 'stream'),
    'deepseek41-4card-pearcenator-v2-uneven': ('DeepSeek 4.1 Flash 1214', 'iqr-v4-1p83', '4x32g', 'pearcenator-v2-uneven-ppc', 'pinned-dynamic', 'stream'),
    'deepseek41-4card-pool36': ('DeepSeek 4.1 Flash 1214', 'u2fast', '4x32g', 'pool36', 'pinned-dynamic', 'stream'),
    'deepseek41-4card-wave4': ('DeepSeek 4.1 Flash 1214', 'u2fast', '4x32g', 'wave4', 'pinned-dynamic', 'stream'),
    'ds-v4-pro-qwen35-9b-heretic-1card': ('DS V4 Pro Qwen35 9B Heretic', 'iq4r-l-v4', '1x32g', '', '', ''),
    'embeddinggemma2-1card': ('EmbeddingGemma2', 'bf16', '1x32g', '', '', ''),
    'ernie55-2card-iqr': ('ERNIE 5.5 Flash', 'iqr-v4-u3', '2x32g', 'dspark', 'stream-dynamic', 'disk disk-fixed stream-fixed'),
    'ernie55-4card': ('ERNIE 5.5 Flash', 'mxfp4-iq8r', '4x32g', 'dspark', 'stream-dynamic', ''),
    'ernie55-4card-iq3rs-dspark': ('ERNIE 5.5 Flash', 'iq3rs-iq8r', '4x32g', 'dspark', 'stream-dynamic', ''),
    'ernie55-4card-iq3rs-ppc-dspark': ('ERNIE 5.5 Flash', 'iq3rs-iq8r', '4x32g', 'dspark-ppc', 'pinned-dynamic', 'disk disk-fixed pinned-fixed stream stream-fixed'),
    'ernie55-4card-ppc': ('ERNIE 5.5 Flash', 'mxfp4-iq8r', '4x32g', 'dspark-ppc', 'pinned-dynamic', 'disk stream stream-fixed'),
    'ernie55-u21-2card': ('ERNIE 5.5 Flash', 'u21', '2x32g', 'dspark', 'stream-dynamic', 'disk disk-fixed stream-fixed'),
    'ernie55-u21-2card-verify3': ('ERNIE 5.5 Flash', 'u21', '2x32g', 'dspark-verify3', 'stream-dynamic', ''),
    'flashnext-1card': ('Flash Next', 'iqr-v4', '1x32g', 'mtp', 'pinned-dynamic', 'disk stream stream-fixed'),
    'flashnext-2card': ('Flash Next', 'iqr-v4', '2x32g', 'mtp', 'pinned-dynamic', 'disk disk-fixed pinned-fixed stream stream-fixed'),
    'flashnext-2card-512k': ('Flash Next', 'iqr-v4', '2x32g', 'mtp-512k', 'pinned-dynamic', 'disk stream'),
    'flashnext-2card-depth3': ('Flash Next', 'iqr-v4', '2x32g', 'mtp-depth3', 'pinned-dynamic', 'stream'),
    'flashnext-2card-looper': ('Flash Next', 'iqr-v4', '2x32g', 'mtp-looper', 'pinned-dynamic', 'disk stream'),
    'flashnext-4card': ('Flash Next', 'iqr-v4', '4x32g', 'mtp', 'vram', ''),
    'flashnext-4card-looper': ('Flash Next', 'iqr-v4', '4x32g', 'mtp-looper', 'vram', ''),
    'flashnext-pp2tp2': ('Flash Next', 'iqr-v4', '4x32g', 'pp2tp2-nodraft', 'vram', ''),
    'flux3-klein-1card': ('Flux3 Klein', 'iq8r', '1x32g', '', '', ''),
    'gemma4-12b-1card': ('Gemma4 12B', 'i8g', '1x32g', '', '', ''),
    'gemma4-31b-1card': ('Gemma4 31B', 'a4', '1x32g', '', '', ''),
    'glm53-flash-4card': ('GLM 5.3 Flash', 'iqr-v4', '4x32g', '', 'stream-fixed', ''),
    'glm53-flash-4card-ppc': ('GLM 5.3 Flash', 'iqr-v4', '4x32g', 'ppc', 'pinned-fixed', 'disk-fixed stream'),
    'glm53-flash-4card-ppc-decode': ('GLM 5.3 Flash', 'iqr-v4', '4x32g', 'ppc-decode', 'pinned-dynamic', 'disk stream'),
    'glm53-flash-4card-ppc-decode-mtp': ('GLM 5.3 Flash', 'iqr-v4', '4x32g', 'ppc-decode-mtp', 'pinned-fixed', 'disk-fixed stream'),
    'gpt-oss-120b-iq4r-v4-4card': ('GPT OSS 120B', 'iq4r-v4', '4x32g', '', 'vram', ''),
    'hy4-2card': ('HY4 Flash', 'iqr-v4-u3', '2x32g', '', 'pinned-dynamic', 'disk stream'),
    'hy4-2card-m300': ('HY4 Flash', 'exl3-v3-m300', '2x32g', '', 'pinned-dynamic', 'disk stream stream-fixed'),
    'hy4-2card-m300-batch2048': ('HY4 Flash', 'exl3-v3-m300', '2x32g', 'batch2048', 'pinned-dynamic', 'stream'),
    'hy4-2card-m300-batch2048-legacy': ('HY4 Flash', 'exl3-v3-m300', '2x32g', 'batch2048-legacy', 'pinned-dynamic', 'stream'),
    'hy4-2card-m300-batch2048-verify3': ('HY4 Flash', 'exl3-v3-m300', '2x32g', 'batch2048-verify3', 'pinned-dynamic', 'stream'),
    'hy4-2card-m300-verify3': ('HY4 Flash', 'exl3-v3-m300', '2x32g', 'verify3', 'pinned-dynamic', 'stream'),
    'hy4-4card-dfly-u4': ('HY4 Flash', 'iqr-v4-u4', '4x32g', 'dfly', 'vram', ''),
    'hy4-4card-m410': ('HY4 Flash', 'exl3-v3-m410', '4x32g', '', 'vram', ''),
    'hy41-4card': ('HY4.1 Flash', 'w4a8-fp8', '4x32g', 'dfly21', 'vram', ''),
    'hy41-iqr-4card': ('HY4.1 Flash', 'iqr-v4', '4x32g', 'dfly21', 'vram', ''),
    'hy41-ktq-2card': ('HY4.1 Flash', 'ktq-m350', '2x32g', 'dfly21', 'pinned-dynamic', 'disk disk-fixed pinned-fixed stream stream-fixed'),
    'hy41-ktq-4card': ('HY4.1 Flash', 'ktq-m350', '4x32g', 'dfly21', 'vram', ''),
    'ideogram-46-dev-iq8r-v4-1card': ('Ideogram 4.6 Dev', 'iq8r-v4', '1x32g', '', '', ''),
    'inkling2-mini-iqr-v4-1card': ('Inkling2 Mini', 'iq4r-v4', '1x32g', 'df2', 'vram', ''),
    'inkling2-mini-iqr-v4-1card-16g': ('Inkling2 Mini', 'iq4r-v4', '1x16g', 'df2', 'pinned-dynamic', 'disk disk-fixed pinned-fixed stream stream-fixed'),
    'krea2-turbo-1card': ('Krea2 Turbo', 'iq8r', '1x32g', '', '', ''),
    'ling-sante-exl3-m300-2card': ('Ling Sante', 'exl3-m300', '2x32g', 'mtp', 'vram', ''),
    'ling-sante-exl3-m300-2card-depth2': ('Ling Sante', 'exl3-m300', '2x32g', 'mtp-depth2', 'vram', ''),
    'ling-sante-exl3-m300-4card': ('Ling Sante', 'exl3-m300', '4x32g', 'mtp', 'vram', ''),
    'ling-sante-w4a8-2card': ('Ling Sante', 'w4a8', '2x32g', 'mtp', 'pinned-dynamic', 'disk stream stream-fixed'),
    'ling-sante-w4a8-2card-depth2': ('Ling Sante', 'w4a8', '2x32g', 'mtp-depth2', 'pinned-dynamic', 'stream'),
    'ling-sante-w4a8-4card': ('Ling Sante', 'w4a8', '4x32g', 'mtp', 'vram', ''),
    'llama-3.1-nemotron-safety-guard-8b-v3-1card': ('Llama 3.1 Nemotron Safety Guard 8B V3', 'bf16', '1x32g', '', '', ''),
    'ltx-2.5-1card': ('LTX 2.5', 'iq8r', '1x32g', 'distilled', '', ''),
    'minicpm5-2b-1card': ('MiniCPM5 2B', 'iq8r', '1x32g', '', '', ''),
    'ministral3-3b-1card': ('Ministral3 3B', 'bf16', '1x32g', 'vision', '', ''),
    'mistral-medium-35-4card': ('Mistral Medium 3.5', 'q4km', '4x32g', '', '', ''),
    'mistral-medium-35-4card-eagle': ('Mistral Medium 3.5', 'q4km', '4x32g', 'eagle', '', ''),
    'mistral-medium-35-4card-q4ks-eagle': ('Mistral Medium 3.5', 'q4ks', '4x32g', 'eagle', '', ''),
    'mistral-medium-35-4card-vision': ('Mistral Medium 3.5', 'q4km', '4x32g', 'vision', '', ''),
    'muse-glimmer-1.5-30b-2card': ('Muse Glimmer 1.5 30B', 'iq8r', '2x32g', '', '', ''),
    'muse-glimmer-1.5-30b-iq4r-2card': ('Muse Glimmer 1.5 30B', 'iq4r', '2x32g', '', '', ''),
    'muse-glimmer-1.5-30b-ktq-1card': ('Muse Glimmer 1.5 30B', 'ktq-m500', '1x32g', '', '', ''),
    'muse-glimmer-1.5-30b-ktq-1card-m450': ('Muse Glimmer 1.5 30B', 'ktq-m450', '1x32g', '', '', ''),
    'muse-glimmer-1.5-30b-ktq-1card-m595': ('Muse Glimmer 1.5 30B', 'ktq-m595', '1x32g', 'df2-v22', '', ''),
    'muse-glimmer-1.5-30b-ktq-1card-m595-v23': ('Muse Glimmer 1.5 30B', 'ktq-m595', '1x32g', 'df2-v23', '', ''),
    'muse-glimmer-1.5-30b-ktq-2card': ('Muse Glimmer 1.5 30B', 'ktq-h650', '2x32g', '', '', ''),
    'muse-glimmer-1.5-30b-ktq-2card-h700': ('Muse Glimmer 1.5 30B', 'ktq-h700', '2x32g', '', '', ''),
    'muse-glimmer-1.5-30b-ktq-2card-m555': ('Muse Glimmer 1.5 30B', 'ktq-m555', '2x32g', 'df2', '', ''),
    'muse-glimmer-1.5-30b-ktq-2card-m595': ('Muse Glimmer 1.5 30B', 'ktq-m595', '2x32g', 'df2-v22', '', ''),
    'muse-glimmer-1.5-30b-ktq-2card-m595-v23': ('Muse Glimmer 1.5 30B', 'ktq-m595', '2x32g', 'df2-v23', '', ''),
    'muse-glimmer-1.5-30b-qad-iq4r-1card': ('Muse Glimmer 1.5 30B', 'qad-iq4r-v4', '1x32g', 'df2', '', ''),
    'muse-glimmer-1.5-30b-u5-1card': ('Muse Glimmer 1.5 30B', 'u5', '1x32g', '', '', ''),
    'muse-glimmer-30b-2card': ('Muse Glimmer 30B', 'iq8r', '2x32g', 'dflash', '', ''),
    'nemochonk-flash-4card': ('NemoChonk Flash', 'iq8r', '4x32g', '', 'stream-dynamic', 'disk'),
    'nemochonk-flash-4card-mtp': ('NemoChonk Flash', 'iq8r', '4x32g', 'mtp', 'stream-dynamic', ''),
    'nemochonk-flash-iq3r-4card': ('NemoChonk Flash', 'iq3r-s', '4x32g', '', 'stream-dynamic', 'disk'),
    'nemochonk-flash-pruned-4card': ('NemoChonk Flash', 'iq3r-s', '4x32g', 'pruned-ppc', 'pinned-dynamic', 'disk disk-fixed pinned-fixed stream stream-fixed'),
    'nemochonk-flash-pruned-iq3r-gptq-4card': ('NemoChonk Flash', 'iq3r-gptq', '4x32g', 'pruned-ppc', 'pinned-dynamic', 'disk stream'),
    'nemochonk-nano-2card': ('NemoChonk Nano', 'iq8r', '2x32g', '', 'pinned-dynamic', 'disk stream stream-fixed'),
    'nemochonk-nano-iq2r-xl-df2-1card': ('NemoChonk Nano', 'iq2r-xl', '1x32g', 'df2', 'vram', ''),
    'nemochonk-nano-iq2r-xl-df2-2card': ('NemoChonk Nano', 'iq2r-xl', '2x32g', 'df2', 'vram', ''),
    'nemochonk-nano-ktq-2card': ('NemoChonk Nano', 'ktq-h385', '2x32g', '', 'pinned-dynamic', 'disk stream stream-fixed'),
    'nemochonk-nano-ktq-2card-mtp': ('NemoChonk Nano', 'ktq-h385', '2x32g', 'mtp', 'pinned-dynamic', 'stream'),
    'nemochonk-nano-ktq-next-m382-2card': ('NemoChonk Nano', 'ktq-next-m382', '2x32g', 'mtp', 'vram', ''),
    'nemochonk-nano-ktq-next-m382-4card': ('NemoChonk Nano', 'ktq-next-m382', '4x32g', 'mtp', 'vram', ''),
    'nemosand-nano-2card': ('NemoSand Nano', 'ktq-h385-q80', '2x32g', '', 'pinned-dynamic', 'disk stream'),
    'nemosand-nano-2card-long': ('NemoSand Nano', 'ktq-h385-q80', '2x32g', 'long', 'pinned-dynamic', 'stream'),
    'nemosand-nano-2card-no-draft': ('NemoSand Nano', 'ktq-h385-q80', '2x32g', 'no-draft', 'pinned-dynamic', 'stream'),
    'nemosand-nano-4card': ('NemoSand Nano', 'ktq-h385-q80', '4x32g', '', 'pinned-dynamic', 'disk stream'),
    'nemosand-nano-4card-no-draft': ('NemoSand Nano', 'ktq-h385-q80', '4x32g', 'no-draft', 'pinned-dynamic', 'stream'),
    'nemotron-3.5-bolt-e4b-exl3-6.0bpw-1card': ('Nemotron Bolt E4B', 'exl3-6bpw', '1x32g', 'dflash', '', ''),
    'nemotron-3.5-embed-1b-bf16-1card': ('Nemotron 3.5 Embed 1B', 'bf16', '1x32g', '', '', ''),
    'nemotron-3.5-embed-8b-ktq-v1-m488-1card': ('Nemotron 3.5 Embed 8B', 'ktq-v1-m488', '1x32g', '', '', ''),
    'nemotron-bolt-74b-2card': ('Nemotron Bolt 74B', 'w4a8', '2x32g', 'dflash', 'vram', ''),
    'nemotron-bolt-74b-2card-fixed': ('Nemotron Bolt 74B', 'w4a8', '2x32g', 'dflash-fixedwindow', 'vram', ''),
    'nemotron-bolt-e4b-a4-1card': ('Nemotron Bolt E4B', 'a4', '1x32g', 'dflash', '', ''),
    'nemotron-bolt-e4b-i8g-1card': ('Nemotron Bolt E4B', 'i8g', '1x32g', 'dflash', '', ''),
    'nemotron-bolt-e4b-i8g-1card-16g': ('Nemotron Bolt E4B', 'i8g', '1x16g', 'dflash', '', ''),
    'nemotron-bolt-e4b-i8g-1card-fixed': ('Nemotron Bolt E4B', 'i8g', '1x32g', 'dflash-fixedwindow', '', ''),
    'nemotron-cascade-3-30b-iq4r-1card': ('Nemotron Cascade 3 30B', 'iq4r-v4', '1x32g', '', 'vram', ''),
    'nemotron-cascade-3-30b-iq6r-1card': ('Nemotron Cascade 3 30B', 'iq6r', '1x32g', '', 'vram', ''),
    'nemotron-cascade-3-30b-iq6r-2card': ('Nemotron Cascade 3 30B', 'iq6r', '2x32g', '', 'vram', ''),
    'nemotron-cascade-3-30b-iq6r-4card': ('Nemotron Cascade 3 30B', 'iq6r', '4x32g', '', 'vram', ''),
    'nemotron-rerank-1card': ('Nemotron 3.5 Rerank 8B', 'bf16', '1x32g', '', '', ''),
    'ornith-1.5-122b-4card': ('Ornith 1.5 122B', 'w4a8', '4x32g', 'df2', 'vram', ''),
    'ornith-1.5-35b-1card': ('Ornith 1.5 35B', 'w4a8', '1x32g', 'mtp', 'vram', ''),
    'ornith-1.5-35b-1card-16g': ('Ornith 1.5 35B', 'w4a8', '1x16g', 'mtp', 'pinned-dynamic', 'disk disk-fixed pinned-fixed stream stream-fixed'),
    'ornith-1.5-35b-1card-depth3': ('Ornith 1.5 35B', 'w4a8', '1x32g', 'mtp-depth3', 'vram', ''),
    'ornith-1.5-9b-1card': ('Ornith 1.5 9B', 'iq8r', '1x32g', '', '', ''),
    'ornith-1.5-9b-1card-16g': ('Ornith 1.5 9B', 'iq8r', '1x16g', '', '', ''),
    'qwen-image-1card': ('Qwen Image 2.1', 'iq8r', '1x32g', '', '', ''),
    'qwen2.5-0.5b-instruct-1card': ('Qwen2.5 0.5B Instruct', 'bf16', '1x32g', '', '', ''),
    'qwen27-iq8r-1card': ('Qwen3.8 27B', 'iq8r-v4', '1x32g', '', '', ''),
    'qwen27-iq8r-2card': ('Qwen3.8 27B', 'iq8r-v4', '2x32g', '', '', ''),
    'qwen27-preview': ('Qwen3.8 27B', 'iq4r-l-v4', '1x32g', 'df2', '', ''),
    'qwen3-asr-1card': ('Qwen3 ASR 1.7B', 'hf', '1x32g', '', '', ''),
    'qwen36-35b-2card': ('Qwen3.6 35B', 'iq8r', '2x32g', '', 'vram', ''),
    'qwen4-35b-1card-16g': ('Qwen4 35B', 'iq4r-v4', '1x16g', 'df2', 'pinned-dynamic', 'disk disk-fixed pinned-fixed stream stream-fixed'),
    'qwen4-35b-1card-16g-brad': ('Qwen4 35B', 'iq4r-v4', '1x16g', 'df2-cap15g', 'pinned-dynamic', 'disk disk-fixed pinned-fixed stream stream-fixed'),
    'qwen4-35b-1card-df2': ('Qwen4 35B', 'iq4r-v4', '1x32g', 'df2', 'vram', ''),
    'qwen4-35b-1card-df2-fixed': ('Qwen4 35B', 'iq4r-v4', '1x32g', 'df2-fixedwindow', 'vram', ''),
    'qwen4-35b-1card-df2-hc-cascade': ('Qwen4 35B', 'iq4r-v4', '1x32g', 'df2-hc-cascade', 'vram', ''),
    'qwen4-35b-1card-df2-iq2r-1215': ('Qwen4 35B', 'iq2r-v4', '1x32g', 'df2-1215', 'vram', ''),
    'qwen4-35b-1card-ktq-m464': ('Qwen4 35B', 'ktq-m464', '1x32g', 'df2', 'vram', ''),
    'qwen4-35b-1card-mtp': ('Qwen4 35B', 'iq4r-v4', '1x32g', 'mtp', 'vram', ''),
    'qwen4-35b-2card-df2': ('Qwen4 35B', 'iq4r-v4', '2x32g', 'df2', 'vram', ''),
    'qwen4-35b-2card-df2-fixed': ('Qwen4 35B', 'iq4r-v4', '2x32g', 'df2-fixedwindow', 'vram', ''),
    'qwen4-35b-2card-df2-fixed-ctl': ('Qwen4 35B', 'iq4r-v4', '2x32g', 'df2-fixedwindow-ctl', 'vram', ''),
    'qwen4-35b-2card-df2-fixed-q4p': ('Qwen4 35B', 'iq4r-v4', '2x32g', 'df2-fixedwindow-q4p', 'vram', ''),
    'qwen4-35b-iq4r-2card': ('Qwen4 35B', 'iq4r-v4', '2x32g', 'mtp', 'vram', ''),
    'qwen4-35b-iq6r-1card-mtp': ('Qwen4 35B', 'iq6r', '1x32g', 'mtp', 'vram', ''),
    'qwen4-35b-iq6r-2card-mtp': ('Qwen4 35B', 'iq6r', '2x32g', 'mtp', 'vram', ''),
    'qwen4-35b-iq8r-2card': ('Qwen4 35B', 'iq8r', '2x32g', 'mtp', 'vram', ''),
    'qwen4-35b-iq8r-df2-2card': ('Qwen4 35B', 'iq8r', '2x32g', 'df2', 'vram', ''),
    'qwen4-35b-pp2tp2': ('Qwen4 35B', 'iq4r-v4', '4x32g', 'df2-pp2tp2', 'vram', ''),
    'relic-y2k-20b-iq8r-v4-1card': ('Relic Y2K 20B', 'iq8r-v4', '1x32g', '', '', ''),
    'sdxl-1card': ('SDXL', 'bf16', '1x32g', '', '', ''),
}

# Extra layouts for existing weights remain explicit even on a matching machine.
_MANUAL_LAYOUTS = {"nemotron-cascade-3-30b-iq6r-2card", "nemotron-cascade-3-30b-iq6r-4card"}
_CREDITS = {
    "muse-glimmer-1.5-30b-qad-iq4r-1card": "magiccodingman",
    "qwen4-35b-1card-16g-brad": "jazzatar",
}
_PROFILES = Path(__file__).resolve().parents[1] / "profiles"
_FEATURES = {
    "df2": "DFlash2", "ppc": "One process per card", "pp2tp2": "PP2 × TP2",
    "fixedwindow": "Fixed draft window", "mtp": "MTP", "cap15g": "15 GiB cap",
    "dspark": "DSpark", "dfly21": "DFly 2.1", "eagle": "EAGLE",
    "v22": "v2.2", "v23": "v2.3", "nodraft": "No draft",
}
_FIELDS = re.compile(r"^ {2}(?:  )?([\w-]+):[ \t]+([^#\r\n]+)", re.M)


def _index():
    profiles, aliases = {}, {"sandbox": "sandbox"}
    for base, (model, quant, hardware, features, policy, siblings) in _FAMILIES.items():
        slug = re.sub("[^a-z0-9]+", "-", model.lower())
        family = "-".join(filter(None, (slug, quant, hardware, features)))
        for option in ["", *siblings.split()]:
            stem = base + ("-" + option if option else "")
            mode = option or policy
            if mode in ("stream", "disk"):
                mode += "-fixed" if policy.endswith("-fixed") else "-dynamic"
            name = family + ("-" + mode if mode else "")
            if stem in profiles or name in aliases or not re.fullmatch("[a-z0-9]+(-[a-z0-9]+)*", name):
                raise ValueError(f"Invalid or duplicate preset {stem} ({name})")
            profiles[stem] = (base, family, name, mode)
            aliases[name] = stem
    for name, stem in aliases.items():
        if name in profiles and name != stem:
            raise ValueError(f"Preset alias {name} hides a storage key")
    return profiles, aliases


_PROFILES_BY_ID, _ALIASES = _index()


def preset_ids():
    """All required storage keys, including the multi-model example."""
    return frozenset(_PROFILES_BY_ID) | {"sandbox"}


def resolve(name):
    """Translate a public identifier, leaving paths and custom names alone."""
    return _ALIASES.get(name.casefold(), name) if isinstance(name, str) else name


def describe_yaml(stem, text):
    """Read only configured scalar policy. Runtime counters are separate."""
    if stem == "sandbox":
        return dict(canonical=stem, label="Sandbox", family=stem, model="Sandbox", quant="",
                    features=[], hardware="", offload=None, cache=None, credit="",
                    context=None, budget_mib=None, slots=None)
    if stem not in _PROFILES_BY_ID:
        return None
    base, family, name, mode = _PROFILES_BY_ID[stem]
    model, quant, hardware, features, _, _ = _FAMILIES[base]
    fields = {k: v.strip() for k, v in _FIELDS.findall(text)}
    offload, _, cache = mode.partition("-")
    active = fields.get("placement") == "expert_tiered"
    if int(fields.get("tp", 1)) * (2 if "pp2tp2" in features else 1) != int(hardware.split("x")[0]):
        raise ValueError(f"{stem}: target layout disagrees with tensor parallelism")
    process = fields.get("process-per-card", "auto")
    if process != "auto" and ("ppc" in features.split("-")) != (process == "true"):
        raise ValueError(f"{stem}: process layout disagrees with {name}")
    if active or cache:
        disk = fields.get("weights-disk-tier") == "true"
        ram = int(fields.get("expert-ram-mib", 0))
        actual = ("stream" if ram else "disk") if disk else "pinned"
        fixed = fields.get("deterministic") == "true"
        if (not active or actual != offload or cache != ("fixed" if fixed else "dynamic")
                or (ram and not disk) or (actual == "disk" and
                    (fields.get("expert-ram-mib") != "0" or fields.get("weights-file-relayout") != "true"))):
            raise ValueError(f"{stem}: expert policy disagrees with {name}")
    labels = [_FEATURES.get(f, f) for f in features.replace("no-draft", "nodraft").split("-") if f]
    if process == "auto" and "ppc" in features.split("-"):
        labels[labels.index(_FEATURES["ppc"])] = "One process per card (automatic selection)"
    count, size = hardware[:-1].split("x")
    layout = f"{count} × {size} GiB"
    tier = {"vram": "VRAM", "pinned": "Pinned RAM", "stream": "RAM streaming",
            "disk": "File streaming"}.get(offload, "")
    label = " · ".join(filter(None, [model, quant.upper(), layout, *labels, tier, cache]))
    def number(key):
        return int(fields[key]) if fields.get(key, "").isdigit() else None
    return dict(canonical=name, label=label, model=model, quant=quant.upper(),
                hardware=hardware, features=labels, family=family, offload=offload or None,
                cache=cache or None, credit=_CREDITS.get(base, ""),
                budget_mib=number("gpu-memory-mib"), context=number("max-model-len"),
                slots=number("max-num-seqs"), pinned_mib=number("host-pool-mib"),
                store_mib=number("expert-ram-mib"),
                opt_in=stem != base or stem in _MANUAL_LAYOUTS,
                automatic_fallback=active and "weights-disk-tier" not in fields)


@lru_cache(maxsize=None)
def _local(stem):
    try:
        text = (_PROFILES / (stem + ".yaml")).read_text(encoding="utf-8")
    except OSError:
        return None
    return describe_yaml(stem, text)


def describe(name):
    """Look up trusted bundled defaults, never guessing settings of user files."""
    stem = resolve(name)
    if stem not in _PROFILES_BY_ID and stem != "sandbox":
        return None
    data = _local(stem)
    return dict(data, features=list(data["features"])) if data else None
