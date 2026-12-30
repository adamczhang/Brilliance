# Choose and run NemoChonk on Windows

Start with the number of **32 GiB RDNA4 cards** you can dedicate to the
model. These are Preview profiles. Check the [model licence](#model-licence)
before downloading. Full and Server include the same serving profiles.

## Recommended Nano 95B-A7B Preview

| Available cards | Start with | Download | Context and slots |
|---|---|---:|---|
| 1 | [Nano IQ2R-XL with DFlash2](#nano-iq2r-xl-with-dflash2) | 34.34 GiB | 32,768 tokens, one slot |
| 2 | [Nano KTQ V1-Next M382](#nano-ktq-v1-next-m382) | 50.56 GiB | 32,768 tokens, up to eight slots |
| 4 | [Nano M382 on four cards](#nano-ktq-v1-next-m382) | Same file | 32,768 tokens, up to eight slots |
| 4 with at least 100 GiB of **available** system RAM | [Pruned Flash 422B IQ3R-S](#pruned-flash-422b-with-pictures) | 160.46 GiB | 32,768 tokens, one slot |

All four choices accept text, tools and still pictures. Flash is a separate
model. For a two-card Nano with native MXFP4 experts, see [IQ8R](#settings-and-scope).

## Profiles

In Full, open **Models**, search for the profile and review its download.
In either edition, run **one** command in PowerShell from the package folder.
Find each PCI bus in Device Manager under **Display adapters → Properties →
Location**. Replace the example bus numbers or let the launcher select cards.

```powershell
& ".\Brilliance Server.cmd" nemochonk-nano-iq2r-xl-df2-1card -Bus 3 -Fetch
& ".\Brilliance Server.cmd" nemochonk-nano-ktq-next-m382-2card -Bus 3,9 -Fetch
& ".\Brilliance Server.cmd" nemochonk-nano-ktq-next-m382-4card -Fetch
& ".\Brilliance Server.cmd" nemochonk-flash-pruned-4card -Fetch
```

`-Fetch` downloads missing files and starts the server. With the file on
disk, replace `-Fetch` with `-Advise` to estimate fit without loading weights.
Omit both switches to start with local files. Get the chat model ID from
`/v1/models`. The presets default to low reasoning effort with a 128-token
reasoning budget. Allow output tokens for the answer too. Clients can
request `high` or `max` to remove that low-effort cap.

### Check the provider before changing a profile

Keep the profile's plugin directive, kernel order and environment lines.
A shared architecture name alone cannot identify the right reader.

| File | Inference provider | Package home and required components |
|---|---|---|
| Nano IQ2R-XL with DFlash2 or either pruned Flash | Radiance with `mesh` | `share\radiance-mesh` supplies `architectures\mistrallarge5.dll` and `kernels\libr4d_mesh.dll`. Keep `libr4d_mesh` ahead of `nano_r4d`. |
| Nano M382 or H385 | KTQ | `share\radiance-ktq` supplies `architectures\nemochonk_ktq.dll`, `ktqi` and `libr4d_nemochonk`. M382 also needs `libr4d_heph` first. |
| Nano or Flash IQ8R | Radiance | `share\radiance` supplies `architectures\mistrallarge5.dll` and `kernels\nano_r4d.dll`. |
| Unpruned Flash IQ3R-S | Radiance with `tp4lab` | `share\radiance-tp4lab` supplies its own `architectures\mistrallarge5.dll`. Keep `nano_r4d` from `share\radiance`. |

The launcher selects the homes. Mesh and TP4-Lab profiles require one
GPU-backed model per launch. Use Desktop or the console. Windows service
installation cannot select these explicit patches.

### Nano IQ2R-XL with DFlash2

[danielcherubini's file](https://huggingface.co/danielcherubini/NemoChonk-Nano-95B-A7B-Preview-Radiance/tree/11bc838b60d36f8c5e60165e7e9f05cba9570017)
includes the drafter and BF16 Pixtral encoder. The one-card profile fits
by placing the encoder and token embeddings in pinned RAM (4.61 GiB).
Both profiles use FP8 KV, three fixed drafts and one slot.

For two cards use `nemochonk-nano-iq2r-xl-df2-2card` with the same file.
Keep `# brilliance-env: RADIANCE_ML5_WRN_FUSE=0` in any copy. It disables
a fused residual operation that caused repeated tokens on Windows.

If you edit a copy for a longer context, run `-Advise` again after each
change to context, batch size or vision. Check the requested layout was
admitted and that every rank has placement figures. Unplaced experts
mean the model did not fit. A drive assignment is a separate count.

- Start with `num-speculative-tokens: 0` to measure without drafting.
  For this DFlash2 file, try 1, 3, 7 or 15 drafts. The draft count plus
  one must be a power of two. Keep coupling off. Adaptive draft depth
  and block or traversal verification also request coupling, which
  this drafter does not support.
- `vision-tower-placement: ram` keeps the encoder weights in host memory.
  The GPU still processes images. For text only, set `mm-max-patches: 0`
  and remove `vision-tower-placement`. This also changes the memory
  available to experts.
- To test prompt processing speed, try `max-num-batched-tokens: 2048`
  in a separate copy. Compare the same uncached prompt and a cached
  follow-up, checking the actual input and cache token counts. A larger
  batch may leave less room for weights or context.

### Nano KTQ V1-Next M382

Both profiles read the [same M382 file](https://huggingface.co/ktquant/nemochonk-nano-95B-a7b-preview-ktq/tree/9974d467bb246b76f7f2783e1abf1f70a88e7268/v1-next).
Keep the `v1-next` subfolder for manual downloads. Both keep all routed
experts in VRAM, share the FP8 KV cache across requests and use the built-in
MTP head. Older KTQ packages without the HEPH decoder cannot read the file.

| Setting | Two cards | Four cards |
|---|---|---|
| Expert split | Each card holds part of each expert (`width`) | Each card holds whole experts (`experts`) |
| Transfer format | `wht6` compresses large transfers. Set `tp-wire: exact` to avoid that quantization. | `exact` |
| Drafting | Three drafts, coupled verification with adaptive depth 1–4 and suffix drafting | Adaptive window up to four drafts |
| Host placement | Pixtral and token embeddings in RAM | Pixtral in RAM |

The MTP core cache defaults to BF16. To try FP8 for both caches, replace
the existing `plugin-options` line in a copy of the **two-card** profile.

```yaml
    plugin-options: {nemochonk_ktq: {expert-split: width, mtp-kv-fp8: true}, ktqi: {moe-h-a8: on}}
```

This can free cache space and change draft acceptance. Remove `mtp-kv-fp8`
or set it to `false` to restore the default.

### Nano KTQ H385

Use `nemochonk-nano-ktq-2card-mtp` for adaptive MTP up to four drafts or
`nemochonk-nano-ktq-2card` to disable drafting. Both use [H385 G128 with
a two-bit MTP head](https://huggingface.co/keptn/nemochonk-nano-95B-a7b-preview-ktq/tree/65e6540f35e0cd196385f21a917ae71ea6d92256)
(50.93 GiB), one 32,768-token slot, exact transfers, BF16 KV and an 8 GiB
pinned pool. Look for `quant=ktq`. The KTQ reader uses `ktqi` for 12
compressed expert layers. The other 16 routed layers use native MXFP4.
The trunk and output head use integer weights. The two-bit head supports
reranking. Keep `libr4d_nemochonk` ahead of `nano_r4d` and `ktqi`.

For the earlier two-draft setup, set `draft-window: fixed` and
`num-speculative-tokens: 2`. Adaptive windows can change output even at
temperature zero.

## Settings and scope

For Nano IQ8R use `nemochonk-nano-2card`. Select
[1337Hero's rebuilt `nemochonk-nano-iq8r.rad`](https://huggingface.co/1337Hero/nemochonk-nano-native-radiance/tree/a917529abc0e5ae385d600b3dcab8bd0980ad584)
(55.15 GiB). The older 56.11 GiB file shares its name but has different
weights. The repository also offers a larger BF16 version for local use.

The rebuild includes Tekken v15, int8 MTP projections and an int8 output
head. The Windows reader scores drafts with the shared output head and
skips the optional two-bit reranker. Look for `mistrallarge5`,
`quant=w8a8_fwht128`, `nano_r4d` and `'mtp' drafts 2 token(s)`. The profile
uses one 32,768-token slot, BF16 KV, exact two-card transfers and an 8 GiB
pinned pool. Leave extra RAM for the encoder and runtime.

## Pictures on Nano

Send the picture and question in the same user message. For the chat API,
use an `image_url` part with a PNG data URL. The files above include Pixtral.
For video, choose a video-capable model such as Glimmer 1.5 or Qwen4 35B.

- Keep `mm-max-patches: 12100` for still images. This allows a square up to
  1,540 pixels per side. Larger inputs are resized. Zero disables pictures.
- `vision-tower-placement: ram` pins encoder weights in system RAM. The GPU
  performs the encoding. With VRAM to spare, try `vision-tower-placement: vram`
  in a profile copy and check the startup placement and patch budget.
- Keep the same picture, template and message history for follow-ups.
  [Check prefix reuse](#flash-startup-and-picture-follow-ups) if encoding repeats.

## Pruned Flash 422B with pictures

Choose the smaller IQ3R-S for a first download. Check **Available** in
Task Manager before loading. The pinned expert pool is only part of the
host memory needed.

| Profile and file | Download | Available RAM | Total pinned expert pool | KV |
|---|---:|---:|---:|---|
| `nemochonk-flash-pruned-4card` · [gostar77 IQ3R-S](https://huggingface.co/gostar77/NemoChonk-Flash-422B-IQ3R-Pruned-RAD/tree/a9a26d7b790a1c94ff9f315a5e392419c22c1d29) | 160.46 GiB | 100 GiB | 52 GiB | BF16 |
| `nemochonk-flash-pruned-iq3r-gptq-4card` · [Pearcenator GPTQ](https://huggingface.co/Pearcenator/NemoChonk-Flash-422B-Pruned-IQ3R-GPTQ-RAD/tree/6e0e1ad31e24051eb59482c971890188511fae0e) | 165.72 GiB | 102 GiB | 54 GiB | FP8 |

Both use one process per card, one 32,768-token slot, three fixed MTP
drafts and suffix drafting. Pixtral stays in pinned RAM. GPTQ also places
embeddings there. Keep `nemochonk-flash-expert-profile.json` beside the YAML.
It ranks experts at load. Each card holds part of every expert. Busy experts
can move into VRAM as you work. For a fixed starting layout throughout a
session set `deterministic: true`. Earlier tests matched reference text more
often with fixed placement. Both modes support pictures.

### If the pinned pool will not fit

Copy the preset beside the original and **replace** these model settings.
Keep the expert recording. Disk streaming requires whole experts. A width
split with `weights-disk-tier: true` fails at startup.

```yaml
    host-pool-mib: 38912
    expert-ram-mib: 0
    weights-disk-tier: true
    plugin-options: {mistrallarge5: {expert-split: experts}}
```

This 38 GiB pool can cause blocking reads from the model file. Use a local
SSD and run `-Advise` again. With about 89 GiB available, the original
profiles needed 79.40 and 81.40 GiB of total pins against allowances of
about 69 GiB. Both smaller configurations passed planning. Only IQ3R-S
served the Brilliance 3 speed workload with these settings.

## Flash 422B-A24B Preview

For **unpruned** Flash, choose the profile by file. All three presets below
use four cards in one process, one 16,384-token slot, BF16 KV and text
input only. They reserve a 12 GiB pinned pool and up to 16 GiB of ordinary
expert RAM. Many experts remain on disk. Check each rank's placement and
allow for slow replies even after startup.

- [EuLocal-Ai IQ8R](https://huggingface.co/EuLocal-Ai/NemoChonk-Flash-422B-A24B-IQ8R-Radiance/tree/68675b76221ad90de109982d763fd0b489ea6e60)
  (229.75 GiB) uses `nemochonk-flash-4card` without drafting or
  `nemochonk-flash-4card-mtp` with two fixed drafts. An empty quantization
  field makes the summary say `quant=bf16`. Confirm the IQ8R filename and
  92 sublayers. The reader uses per-tensor encodings for the IQ8R trunk and
  MXFP4 experts, eight indexer heads and logit-space routing. Keep BF16 KV.
- [Pearcenator IQ3R-S](https://huggingface.co/Pearcenator/NemoChonk-Flash-422B-IQ3R-RAD/tree/ded7cfb2b05b68c09e4198e7480dbb937a2c9e5c)
  (176.27 GiB) requires `nemochonk-flash-iq3r-4card` with TP4-Lab.
  The IQ8R reader expects one scale group across the trunk. This file uses
  128-column groups for `gdp_out` and `ffn_latent_out` and trellis-coded
  experts. A `gdp_out` refusal is a reason to check the profile. An earlier
  short functional check used drafting off. The file was unavailable for
  the Brilliance 3 review, so only the configuration was parsed.

## Brilliance 3 speed card

These are **total decode tokens per second** on Windows 11 with 32 GiB
R9700s, a Ryzen 9 9950X3D and about 126 GiB usable RAM. The cards used a
−400 MHz core offset, −20% board power (240 W), −75 mV and 2700 MHz VRAM.
Each load had a 32-token warm-up. Short greedy story prompts generated 256
tokens including reasoning. One stream combines three serial replies.
Concurrent rates span the first token across streams to the last.

| Profile measured | 1 stream | 2 streams | 4 streams | 8 streams |
|---|---:|---:|---:|---:|
| Nano IQ2R-XL, one card | 127.03 | — | — | — |
| Nano M382, two cards | 194.52 | 315.05 | 516.72 | 853.73 |
| Pruned Flash IQ3R-S, four cards, **38 GiB copy with disk streaming** | 53.28 | — | — | — |

The other Nano profiles and both unpruned IQ8R profiles had planning checks
only in this review. For M382 the matched previous package reached 202.11
and 327.27 tok/s with one and two streams. Both new runs were lower at those
levels. At eight streams the previous median was 846.09 tok/s. Draft
acceptance alone did not explain the differences.

## Earlier Windows measurements

These results used R9700s with a −400 MHz core offset, −25% board power,
−25 mV and 2518 MHz VRAM. Workloads differ from the short speed card above.

### Nano image and text checks

On two cards, IQ8R peaked at 27.43 GiB per card with the encoder in RAM
and 29.57 GiB with it in VRAM. Both placements identified two pictures,
answered a follow-up and served text after a malformed PNG. Eighteen greedy
text cases matched token for token with MTP on.

H385 peaked at 24.97 GiB per card and passed picture, follow-up, recovery
and tool checks. With both encoders in RAM the earlier text card measured
196.0 tok/s for H385 and 138.4 for IQ8R. In a separate three-prompt comparison
with 5,000 input tokens each, H385's median was 196.05 tok/s with adaptive
drafts up to four and 184.82 with two fixed drafts.

### Pruned IQ3R-S

On four cards with the original 52 and 54 GiB pools, the first request used
5,000 uncached input tokens and generated 256. The tests allowed extra VRAM for the display. The median covers three
different prompts. Five-pass BetterBench used a separate workload.

| File | First token | First request | First decode, tok/s | Median decode, tok/s | BetterBench, tok/s |
|---|---:|---:|---:|---:|---:|
| IQ3R-S | 4.55 s | 8.21 s | 69.70 | 84.66 | 111.7 |
| GPTQ | 4.74 s | 8.73 s | 63.95 | 87.13 | 109.7 |

An optional coupled-drafting experiment reached 115.8 tok/s on IQ3R-S
and 110.1 on GPTQ in BetterBench. To reproduce that setup in a copy, use
the ranked Tekken v15 `nemochonk-draft-vocab.txt` from the pruned IQ3R-S
repository. Add `spechub` after `libr4d` in the kernel list. Under
`plugin-options.mistrallarge5` keep `expert-split: width` and set
`draft-vocab` to the full path with forward slashes and `draft-vocab-rows: 49152`.
On the model set `draft-coupling: on`, `draft-verify: traversal`,
`draft-depth: adaptive` and `max-num-batched-tokens: 256`. The shipped
profiles need no extra vocabulary file.

## Flash startup and picture follow-ups

### Diagnose Windows error 1455

1. In **Task Manager → Performance → Memory → Committed**, subtract the first
   number from the second. Compare the remaining commit with `planned Windows commit`
   across all ranks. Device pools can count alongside host allocations.
2. Check **Available** separately. A failed staging pin can indicate too little
   physical RAM or too little commit. Close other applications, shorten the
   context or reduce slots. If commit is tight, allow the page file to grow
   on a drive with space. It contributes to the limit even at zero usage.
   Pinned buffers still require physical RAM.
3. Save the main log and every rank log. Desktop includes the ends of rank
   logs on failure. A specific error in `server.rank2.log` may explain a
   generic main-log failure. With `-Background` give each attempt its own
   `-Log` name so the rank logs keep distinct base names.

Roberto Franchetti's custom full Flash IQ3R-S setup used vision in RAM
and one 512K slot on four 32 GiB cards. Committed rose from 28 to 271 GB.
The log showed 123.40 GiB pinned plus 29.95 GiB per card. Some starts
failed with a 288 GB limit. Adding 64 GiB of page file raised the limit to
352 GB and he reported repeated successful starts. This establishes startup
only. A 512K prompt was outside that check.

### Find out whether a picture was reused

Compare `prefix-resume: exact` and `nearest` in separate fresh sessions
with identical pictures, templates and messages. Check changes in
`encode_items`, `encode_ns` and time to first token. Partial prefix matches
can require another encode. A new copy in a later message needs its own
encode. Nearest can change the answer relative to a fresh prefill.

For example, `exact` on a 2,048-token grid can resume an 8,579-token prompt
at 8,192. With 16-token blocks, `nearest` ordinarily skips 8,576 because
384 saved tokens fall below the 512-token threshold. If another whole
picture fits by 8,560, the engine keeps a snapshot there, leaving a block
for the assistant prompt to change. Reuse requires a matching prefix and
a retained snapshot.

## Converting a Nano release yourself

Use **Full** for conversion. Server can serve the resulting file. Run from
Full's active folder (`current` after an update) with a native Mistral Nano
release or a fine-tune in the same layout. Change the input path and choose
a new output filename. Windows conversion is CPU-only and refuses `--gpus`.

1. Create a Hugging Face tokenizer from `tekken.json` with the bundled Python
   helper. The release lacks `tokenizer.json`.
2. Convert with the IQ8R recipe. Keep `--max-spec 2` to include the MTP
   head. Omitting it triggers a converter warning and drafting profiles
   later report “the container has no MTP head”.

```powershell
$release = 'C:\models\Nano'
$template = 'share\radiance\chat-templates\mistrallarge5.jinja'
.\bin\tekken-to-hf.cmd "$release\tekken.json" "$release\hf-tokenizer" --chat-template $template
.\bin\rad-convert.exe $release `
  --recipe share\radiance\recipes\nemochonk-nano-iq8r.recipe `
  --tokenizer "$release\hf-tokenizer\tokenizer.json" --chat-template $template `
  --set quantization_config.quant_method=w8a8 --set quantization_config.fmt=fwht128 `
  --max-spec 2 -o nemochonk-nano-iq8r.rad
```

IQ8R conversion supports one or two cards. At four cards each share of
`blk.*.gdp_out` is 384 columns wide and int8 needs whole 256-column scale
groups. For four cards use `nemochonk-nano-native.recipe` or no recipe,
omit the IQ8R quantization overrides and keep `--max-spec 2`. The BF16 trunk
makes a larger file. Pictures require Pixtral weights, vision metadata and
image tokens. Set `mm-max-patches: 0` for older text-only files.

When writing a new file with `--reuse`, the converter falls back to older
Mesh `mtp.mtp.blk.*` names only if `mtp.blk.*` is absent. In-place updates
require exact names.

## Model licence

Read the [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/1337Hero/nemochonk-nano-native-radiance/blob/a917529abc0e5ae385d600b3dcab8bd0980ad584/LICENSE)
or open `/terms/licenses/mistral-5-ecosystem` on the server. Include the
copyright and permission notices with copies or substantial portions.
Section 2 requires a separate commercial licence before use if you or an
affiliate operate a Model as a Service business or combined revenue exceeds
US$1 billion over any consecutive 12 months. See section 3 for exceptions
for temporary internal evaluation and use through Mistral's official products.

Back to Models · Open `docs\SUPPORT.md` offline or [read Models online](https://github.com/adamczhang/Brilliance/blob/main/win/SUPPORT.md).
