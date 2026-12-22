# Flash-Next Coder IQ1_M on Windows

This experimental profile targets [ISTA-DASLab Qwen3.8-Flash-Next GSQ-RCO Coder](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/tree/bba88856f8c3c0c9e40e45f82d05e228b814ac43)
on one 32 GiB RDNA4 card. It uses [zzpanic's plugin](https://github.com/zzpanic/gguf-on-radiance/releases/tag/v0.1.4).
It accepts a specially packed `.rad` file. Other GGUF models have different layouts.
Review the Flash-Next terms at `/terms` and the terms for each input before use.

The v0.1.4 Windows packer also accepts ISTA-DASLab Flash-Next IQ3_S,
IQ3_XXS, IQ2_XS and Q2_0 pairs in a separate input directory. For Q2_0
supply the matching raw BF16 n-gram projection as `ple_key-bf16.bin`
beside the projector. The Coder profile and memory estimates below apply
only to Coder IQ1_M. The other builds have no verified Windows model run.

## Use the prebuilt model

The [Coder IQ1_M pack with MTP](https://huggingface.co/dad-vibes/Qwen3.8-Flash-Next-GSQ-RCO-Coder-IQ1_M-MTP-rad)
includes the draft head and the vision projector. Follow the model card to
join and verify all six parts, then set `$out` to the joined file and skip
to [Serve locally](#serve-locally). Allow 115 GiB for the parts and joined
file together. The finished file is 61,433,487,360 bytes. Its SHA-256 is
`850bf2c9274fe8a93fd25786084c9685dba9474228a81515d5f6de5165e47743`.

Use a Brilliance build with the Coder profile and both plugins listed below.
The 2026.12.18 Hotfix and r2 downloads predate this plugin.

## Pack local inputs

Use 64-bit Python 3.11 or later. Put the BF16 projector
`mmproj-Qwen3.8-Flash-Next-BF16.gguf` at the input root. Keep the two
IQ1_M GGUF shards together in the Hub's `IQ1_M` subdirectory or put both
at the root. For MTP, supply the original
[Flash-Next IQR-V4 donor](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4/tree/679c943216e5a33da5f458b5da378586219e874b).
The packer uses the CPU and hides GPUs. It makes no downloads. Use absolute
ASCII paths on a fixed local disk without junctions. Allow space for the
57.21 GiB output plus the skeleton and logs. Keep the work directory
until the result has been checked.

**Conversion can consume nearly all available host RAM.** During the Windows
conversion, mapped files left only 0.3 GiB available until the operator
trimmed the converter's working set. Use the prebuilt file to avoid this step.

From an extracted Windows package, set the paths and check the plan first.

~~~powershell
$brl = (Get-Location).Path
$inputDir = 'D:\Coder\inputs'
$out = 'D:\Coder\qwen3.8-flash-next-coder-iq1_m.rad'
$donor = 'D:\Coder\qwen3.8-next-flash-iqr-v4.rad'
python -I -B .\tools\gguf-coder\pack_windows.py $inputDir $out --bin "$brl\bin" --home "$brl\share\radiance" --donor $donor --plan-only
~~~

Review the plan and repeat without `--plan-only` to write the pack.
An existing output is refused. The converter checks the draft weights and
records a SHA-256 digest. Keep `q4g_stub.dll` beside the packer. It is used
only during conversion.

## Serve locally

~~~powershell
$out = 'D:\Coder\qwen3.8-flash-next-coder-iq1_m.rad'
.\serve.ps1 experimental/flashnext-coder-gguf-1card -Model $out -Bus 3
~~~

Replace the example bus with the PCI bus of your card. The preset starts
one 32K session with int8 KV, an 8 GiB host pool, disk-backed n-grams and
a host-resident vision tower. Requests that name no reasoning effort get
`medium` (the template's own default is `xhigh`). It selects
`qwen4exp_gguf` and the private `q4g_kernels` home. One-token MTP uses reranking and coupling. For a pack
created with `--no-mtp` in place of `--donor`, use a copy of the profile
with `num-speculative-tokens: 0` and `draft-coupling: off`.

## Windows validation

On one Radeon AI PRO R9700 at -20% power, -20 mV and 2518 MHz VRAM,
the preset loaded the joined model and used up to 29.67 GiB of VRAM
in sampled readings. Short prompts checked Python generation, sampled
counting, a structured tool call, two image colors and text after vision.
The tool was never executed. MTP proposed and accepted tokens, and the
greedy Python reply matched a separate run with drafting disabled.
These checks cover short prompts only. Long-context quality and throughput
remain unmeasured.

Windows uses ordinary HIP launches and the original quantized expert blocks.
The upstream Linux speed figures use different kernels and launch settings.
