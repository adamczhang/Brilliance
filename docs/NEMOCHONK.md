# NemoChonk Nano and Flash on Windows

## Recommended Nano 95B-A7B Preview

For one 32 GiB RDNA4 card choose [Nano IQ2R-XL with DFlash2](#nano-iq2r-xl-with-dflash2).
For two 32 GiB RDNA4 cards we recommend [Nano M382 with MTP](#nano-ktq-v1-next-m382).
To run the same Nano M382 file on four cards, use `nemochonk-nano-ktq-next-m382-4card`.
[Pruned Flash](#pruned-flash-422b-with-pictures) is a separate four-card model. All three accept pictures.

For Nano IQ8R on two cards, choose `nemochonk-nano-2card` in Models.
The profile fetches `nemochonk-nano-iq8r.rad` (55.15 GiB)
from [`1337Hero/nemochonk-nano-native-radiance`](https://huggingface.co/1337Hero/nemochonk-nano-native-radiance/tree/a917529abc0e5ae385d600b3dcab8bd0980ad584). This revision includes int8 MTP projections, an int8 output head and the Tekken v15 tokenizer.
The Windows plugin scores drafts with the shared output head and skips the optional two-bit reranker. The earlier 56.11 GiB file has the same name and different weights.

The repository also offers a larger BF16 version. Select `nemochonk-nano-iq8r.rad`
if you download manually. Existing BF16 files can still be selected locally.

Find each card’s PCI bus under Device Manager, Display adapters, Properties, Location.
From the package folder, substitute your two bus numbers for 3 and 9.

```powershell
.\serve.ps1 nemochonk-nano-2card -Fetch -Bus 3,9
```

## Settings and scope

The profile serves one 32,768-token session with native MXFP4 experts, an IQ8R trunk,
exact TP2 exchanges and an 8 GiB pinned host pool. Allow additional host memory
for the runtime. The startup log should show `mistrallarge5`, `quant=w8a8_fwht128`,
`nano_r4d` and
`'mtp' drafts 2 token(s)`. No separate drafter is needed.

Low reasoning effort defaults to a 128-token reasoning budget. Give the request
enough output tokens for the answer as well. Clients can request `high` or `max`
effort for more reasoning. Those levels do not use the low-effort cap.

## Nano IQ2R-XL with DFlash2

[Daniel’s 34.34 GiB file](https://huggingface.co/danielcherubini/NemoChonk-Nano-95B-A7B-Preview-Radiance/tree/11bc838b60d36f8c5e60165e7e9f05cba9570017)
contains the DFlash2 drafter and the BF16 Pixtral tower. Choose the profile that matches the card count.
Both keep the tower and token embeddings in system RAM (4.61 GiB pinned), use the mesh plugin and
offer one 32,768-token session for text, tools and pictures. Use Desktop or the console.
The two-card profile disables a fused residual operation that caused repeated tokens on Windows.
Keep the profile's environment line when copying it.

```powershell
.\serve.ps1 nemochonk-nano-iq2r-xl-df2-1card -Fetch -Bus 3
.\serve.ps1 nemochonk-nano-iq2r-xl-df2-2card -Fetch -Bus 3,9
```

## Pictures on Nano

The recommended file contains its own Pixtral encoder. Send a picture with
the question in a user message, for example as an `image_url` part containing
a PNG data URL. No sidecar is needed. The profile allows 12,100 patches
(a square image up to 1,540 pixels on each side). Larger pictures are resized.
The encoder handles still images. Use Glimmer 1.5 or Qwen4 35B for video.

The profile pins the encoder weights in system RAM. Encoding still runs on the GPU.
To keep the weights on the cards instead, copy the profile and change
`vision-tower-placement: ram` to `vision-tower-placement: vram` under the model.
Keep `mm-max-patches: 12100` in either case. Setting it to zero disables pictures.
The startup log shows the actual encoder placement and the patch budget.

On two R9700s (core −400 MHz, board power −25%, −25 mV,
VRAM 2518 MHz), peak usage was 27.43 GiB per card with the encoder in RAM
and 29.57 GiB with it in VRAM. Both configurations identified two pictures,
answered a follow-up and continued serving text after rejecting a malformed PNG.
The 18 greedy text cases matched token for token with MTP enabled.

## Profiles

In Desktop, open Models and choose the matching profile. From
PowerShell, use the commands below with your own PCI bus numbers. Omit
`-Fetch` when you already have the file at the profile path. The paired presets use
one session, exact TP exchanges and BF16 KV. Choose the `-mtp` variant for
drafting with the model’s built-in head. The base name disables
drafting. The two variants share one download. If you need to compare outputs,
keep the prompt and sampling settings fixed. Generated text can differ.

### Nano KTQ V1-Next M382

[Download M382](https://huggingface.co/ktquant/nemochonk-nano-95B-a7b-preview-ktq/tree/9974d467bb246b76f7f2783e1abf1f70a88e7268/v1-next)
with either command. Both profiles use the same 50.56 GiB file.

```powershell
.\serve.ps1 nemochonk-nano-ktq-next-m382-2card -Fetch
.\serve.ps1 nemochonk-nano-ktq-next-m382-4card -Fetch
```

M382 needs the HEPH decoder in this build. Older KTQ packages cannot read
these routed experts. Keep `libr4d_heph` first if you edit the kernel list.
The two-card profile splits each expert across the cards. The four-card
profile assigns whole experts to cards. Both use FP8 KV, MTP and a Pixtral
tower in system RAM for pictures, with up to eight sessions sharing the cache.
The two-card profile compresses large transfers with WHT6. Use
`tp-wire: exact` to avoid that additional quantization.

The default keeps the MTP draft head's core cache in BF16 and the main
cache in FP8. To use FP8 for both, change the existing model option line
in a copy of the two-card profile. Keep the expert split and activation setting.

```yaml
    plugin-options: {nemochonk_ktq: {expert-split: width, mtp-kv-fp8: true}, ktqi: {moe-h-a8: on}}
```

This can free cache space and change how often the main model accepts a draft.
Set `mtp-kv-fp8` to `false` or omit it to restore the default.

### Nano KTQ H385

Use `nemochonk-nano-ktq-2card` on two 32 GiB RDNA4 cards.
The profile selects only
[`nemochonk-nano-95b-a7b-preview-ktq-v1-h385-g128-mtp2b-s98k.rad`](https://huggingface.co/keptn/nemochonk-nano-95B-a7b-preview-ktq/tree/65e6540f35e0cd196385f21a917ae71ea6d92256)
(50.93 GiB, G128 with a two-bit MTP head). It uses a 32,768-token context and an 8 GiB host pool. The
`nemochonk_ktq` architecture loads `ktqi` for the 12 compressed expert layers.
The other 16 routed layers keep native MXFP4 weights. The trunk and output
head use integer weights. The KTQ profiles put `libr4d_nemochonk` before
`nano_r4d` and `ktqi` for optimized sparse attention, routing and GDP.
A two-bit draft head can use reranking when present. The log should report `quant=ktq`.

The H385 MTP variant adapts its draft window up to four tokens. In a three-prompt
check with 5,000 input tokens per prompt it reached 196.05 tokens/s median,
up from 184.82 with two fixed drafts. The window can vary between runs, so
text can change at temperature zero. To compare against the previous settings
use `draft-window: fixed` and `num-speculative-tokens: 2`.

For faster single chats with pictures, try the MTP variant below. On the same pair
of R9700s and settings as above, with both encoders in system RAM, H385 decoded
at 196.0 tok/s and IQ8R at 138.4 tok/s on the text speed card. H385 peaked at
24.97 GiB per card and passed the picture, follow-up, recovery and tool checks.
It uses a different quantization. Compare the answers on your own tasks.

```powershell
.\serve.ps1 nemochonk-nano-ktq-2card-mtp -Fetch -Bus 3,9
```

### Pruned Flash 422B with pictures

Choose [Pruned IQ3R-S](https://huggingface.co/gostar77/NemoChonk-Flash-422B-IQ3R-Pruned-RAD/tree/a9a26d7b790a1c94ff9f315a5e392419c22c1d29) for a first download.
Use `nemochonk-flash-pruned-4card` on four 32 GiB RDNA4 cards with
100 GiB of system RAM available. The 160.46 GiB file uses BF16 KV.
Its 52 GiB pinned expert pool spans all four processes.

[Pruned IQ3R GPTQ](https://huggingface.co/Pearcenator/NemoChonk-Flash-422B-Pruned-IQ3R-GPTQ-RAD/tree/6e0e1ad31e24051eb59482c971890188511fae0e) is a 165.72 GiB alternative with FP8 KV. Use
`nemochonk-flash-pruned-iq3r-gptq-4card` with 102 GiB available.
Its pinned pool totals 54 GiB.

Both profiles use the mesh plugin, with one process per card, one 32K
session, three MTP drafts and suffix drafting. They serve text, tools and
pictures with Pixtral in host RAM. Launch from Desktop or the console.
Windows service mode cannot select this plugin explicitly.
Keep `nemochonk-flash-expert-profile.json` beside the profiles. The
recording ranks experts for initial placement. Each card holds part of
every expert, and experts move between VRAM and pinned RAM as requests
arrive. To allow streaming in a copy, see section 4 of `MEMORY.md`.

### Pruned IQ3R-S

On four R9700s at the README settings, the first request used 5,000
uncached input tokens and generated 256. Median decode covers three
different prompts. BetterBench used five passes on a separate workload.

| File | First token | Full first request | First decode, tok/s | Median decode, tok/s | BetterBench, tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| IQ3R-S | 4.55 s | 8.21 s | 69.70 | 84.66 | 111.7 |
| GPTQ | 4.74 s | 8.73 s | 63.95 | 87.13 | 109.7 |

For coupled drafting with a local copy of the ranked Tekken v15
`nemochonk-draft-vocab.txt` from the IQ3R-S repository, add `spechub`
after `libr4d` in the kernel list of a profile copy. Under
`plugin-options.mistrallarge5`, keep `expert-split: width`, set
`draft-vocab` to the full path with forward slashes and set
`draft-vocab-rows: 49152`. Set `draft-coupling: on`, `draft-verify: traversal`
and `draft-depth: adaptive` on the model. At `max-num-batched-tokens: 256`
this measured 115.8 tok/s on IQ3R-S and 110.1 on GPTQ in BetterBench.
The standard profiles work without this additional file.

**For repeatable text**, set `deterministic: true`. Fixed placement matched the reference
continuations more often than dynamic placement on four R9700s at the Nano settings.
Both placements support pictures. The supplied profiles favour decode speed on the
5,000-token prompts above.

```powershell
.\serve.ps1 nemochonk-flash-pruned-4card -Fetch -Bus 3,6,9,32
```

### Flash 422B-A24B Preview

Use `nemochonk-flash-4card` on four 32 GiB RDNA4 cards with a local SSD.
The profile selects
[`nemochonk-flash-422b-a24b-preview-iq8r.rad`](https://huggingface.co/EuLocal-Ai/NemoChonk-Flash-422B-A24B-IQ8R-Radiance/tree/68675b76221ad90de109982d763fd0b489ea6e60)
(229.75 GiB). It uses the `mistrallarge5` architecture with 92 sublayers,
eight indexer heads and logit-space routing. Both models load `nano_r4d`.

The Flash file leaves its overall quantization field empty. The startup
summary therefore prints `quant=bf16`. The plugin reads the individual
tensor encodings for the IQ8R trunk and MXFP4 experts. Check the filename
and 92-layer count to identify this model.

The 16,384-token preset reserves a 12 GiB pinned pool and allows 16 GiB
of ordinary RAM for experts. Leave extra RAM for the runtime and Windows.
Many experts remain on disk, so requests can be slow even after startup.
Check the startup log for each rank's placement. The much larger upstream
Linux host pool and rotated KV cache settings do not apply to this preset.

Other Flash conversions may not load. The plugin reads one int8 scale group
across the trunk and MXFP4 routed experts. IQ3R-S Flash files store `gdp_out`
and `ffn_latent_out` with their own 128-column groups and the experts as
trellis codes, so this plugin refuses them and names `gdp_out`.
Keep `kv-cache-dtype: bf16`. This plugin serves no other cache.

One IQ3R-S file has its own profile and plugin:
[`nemochonk-flash-422b-iq3r-s.rad`](https://huggingface.co/Pearcenator/NemoChonk-Flash-422B-IQ3R-RAD/tree/ded7cfb2b05b68c09e4198e7480dbb937a2c9e5c)
(176.27 GiB) on four cards. It passed a short functional check with one
session, 16,384 tokens and drafting off. Nothing else was tested, and there
is no drafting profile for it.

```powershell
.\serve.ps1 nemochonk-flash-iq3r-4card -Fetch -Bus 3,6,9,32
```

To run the IQ8R file with drafting:

```powershell
.\serve.ps1 nemochonk-flash-4card-mtp -Fetch -Bus 3,6,9,32
```

### Flash startup and picture follow-ups

Windows error 1455 means a request for committed memory failed. The RAM left
in the plan is a physical memory estimate. Windows can charge device memory
against the commit limit as well. With one process per card, look for
`planned Windows commit` in the startup log. It compares the pools and
staging across all ranks with the available system commit before allocation.
In Task Manager, open **Performance → Memory → Committed**. Subtract the
first number from the second to see how much more Windows can commit.
The page file contributes to the limit even when it shows zero bytes in use.
Leave room for temporary allocations during startup and for other applications.

One user loaded the full Flash IQ3R-S with vision in RAM and one 512K slot
on four 32 GiB cards. Committed rose from 28 to 271 GB. The log showed
123.40 GiB pinned and 29.95 GiB per card, about 243 GiB combined. With a
288 GB limit, some starts failed. Adding 64 GiB of page file space raised
the limit to 352 GB and the user reported repeated successful starts.
This was a custom configuration. A successful start alone does not test
a 512K prompt.

If commit is tight, close other applications, shorten the context, reduce
the session count or allow Windows to grow the page file on a drive with
space. A larger page file cannot supply physical RAM for a pinned staging
window. If the loader cannot pin a staging window, compare the available
RAM and commit readings at the failure. That error alone cannot tell you
which limit was reached.

On a failed start, Desktop includes errors from the ends of the per-card
logs in the startup log. A message from `server.rank2.log`, for example,
can explain why the main log only says “out of memory.” Save the main log
and all rank logs before retrying. If you use `serve.ps1 -Background`,
give each attempt a different `-Log` name, such as `flash-01.log` and
`flash-02.log`. Each card's log uses the same base name.

Follow-ups can encode the picture again if only part of it fits in the
reusable prefix. To compare `prefix-resume: exact` with `nearest`, use the
same picture, template and messages in a fresh session for each setting.
Check the changes in `encode_items` and `encode_ns` as well as time to
first token. Nearest can change the result relative to a fresh prefill.

For example, on a 2,048-token grid, `exact` can resume an 8,579-token
prompt at 8,192. With 16-token blocks, `nearest` normally skips a tail
snapshot at 8,576 because it saves only 384 tokens, below the 512-token
threshold. If a whole additional picture fits by 8,560, Brilliance now
keeps a snapshot there, leaving a block for the assistant prompt to change.
Reuse still requires a matching prefix and a retained snapshot. A new
copy of the picture in the next message needs a new encode.

## Converting a Nano release yourself

When writing a new file with `--reuse`, the converter recognizes the older
Mesh `mtp.mtp.blk.*` names if the corresponding `mtp.blk.*` weight is
absent. Current names take precedence. In-place updates require exact names.


You can convert Mistral's native Nano release, or a fine-tune in the same layout, with
the package's `bin\rad-convert.exe`. Conversion uses the CPU only. The release ships
`tekken.json` and no `tokenizer.json`. Make one first with `bin\tekken-to-hf.cmd`,
which runs `libexec\brilliance\tekken_to_hf.py` with the package's own Python:

```powershell
.\bin\tekken-to-hf.cmd <release>\tekken.json <release>\hf-tokenizer --chat-template share\radiance\chat-templates\mistrallarge5.jinja
```

Then convert with one of the recipes in `share\radiance\recipes`. Pass `--max-spec 2`.
Without it, rad-convert leaves out the MTP draft head and warns. Drafting profiles,
including `nemochonk-nano-2card`, then refuse the file with "the container has no
MTP head".

```powershell
.\bin\rad-convert.exe <release> --recipe share\radiance\recipes\nemochonk-nano-iq8r.recipe --tokenizer <release>\hf-tokenizer\tokenizer.json --chat-template share\radiance\chat-templates\mistrallarge5.jinja --set quantization_config.quant_method=w8a8 --set quantization_config.fmt=fwht128 --max-spec 2 -o nemochonk-nano-iq8r.rad
```

An IQ8R Nano file serves on one or two cards only. Four cards refuse it, because
each card's share of `blk.*.gdp_out` is 384 columns wide and an int8 weight needs
whole 256-column scale groups. For four cards, convert the release without a recipe,
or with `nemochonk-nano-native.recipe`, and pass `--max-spec 2`. The native file
is larger and keeps the BF16 trunk. For pictures, the converted file must
include the Pixtral weights, vision metadata and image tokens. An older file
converted without the tower can still serve text with `mm-max-patches: 0`.

## Model licence

Read the [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/1337Hero/nemochonk-nano-native-radiance/blob/a917529abc0e5ae385d600b3dcab8bd0980ad584/LICENSE).
It requires attribution with copies and includes commercial terms for Model as a
Service businesses and groups above the revenue threshold in section 2. Section 3
describes exceptions. The licence is also available from the running server at
`/terms/licenses/mistral-5-ecosystem`.
