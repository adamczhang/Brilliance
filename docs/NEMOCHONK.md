# NemoChonk Nano and Flash on Windows

## Recommended Nano 95B-A7B Preview

For text chat on two 32 GiB RDNA4 cards, choose `nemochonk-nano-2card` in Models.
The profile fetches `nemochonk-nano-iq8r.rad` (56.11 GiB)
from [`1337Hero/nemochonk-nano-native-radiance`](https://huggingface.co/1337Hero/nemochonk-nano-native-radiance/tree/438fad5e92cefd912a5bb40d7d92f74036739767). The container includes the draft head and Tekken v15 tokenizer.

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

The Windows plugin serves text only. The file also contains vision weights.
This profile has no image encoder.

## Experimental text profiles

In Desktop, open Models and choose the matching experimental profile. From
PowerShell, use the commands below with your own PCI bus numbers. Omit
`-Fetch` when you already have the file at the profile path. Both presets use
one session, exact TP exchanges and BF16 KV. Choose the `-mtp` variant for
two-token drafting with the model’s built-in head. The base name disables
drafting. The two variants share one download. If you need to compare outputs,
keep the prompt and sampling settings fixed. Generated text can differ.

### Nano KTQ H385

Use `nemochonk-nano-ktq-2card` on two 32 GiB RDNA4 cards.
The profile selects only
[`nemochonk-nano-95b-a7b-preview-ktq-v1-h385-iq8r.rad`](https://huggingface.co/keptn/nemochonk-nano-95B-a7b-preview-ktq/tree/640356d15c98956f79b83c9803dcb6bfc53be5c5)
(50.93 GiB). It uses a 32,768-token context and an 8 GiB host pool. The
`nemochonk_ktq` architecture loads `ktqi` for the 12 compressed expert layers.
The other 16 routed layers keep native MXFP4 weights. The trunk and output
head use integer weights. The experimental KTQ profiles put `libr4d_nemochonk` before
`nano_r4d` and `ktqi` for optimized sparse attention, routing and GDP.
A two-bit draft head can use reranking when present. The log should report `quant=ktq`.

```powershell
.\serve.ps1 experimental/nemochonk-nano-ktq-2card-mtp -Fetch -Bus 3,9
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

```powershell
.\serve.ps1 experimental/nemochonk-flash-4card-mtp -Fetch -Bus 3,6,9,32
```

## Converting a Nano release yourself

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
is larger and keeps the BF16 trunk. Both kinds skip the vision tensors, as the
Windows plugin serves text only.

## Model licence

Read the [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/1337Hero/nemochonk-nano-native-radiance/blob/438fad5e92cefd912a5bb40d7d92f74036739767/LICENSE).
It requires attribution with copies and includes commercial terms for Model as a
Service businesses and groups above the revenue threshold in section 2. Section 3
describes exceptions. The licence is also available from the running server at
`/terms/licenses/mistral-5-ecosystem`.
