# The Looper on Brilliance

Brilliance carries [Radiance Looper](https://github.com/adamczhang/Radiance-Looper) (Apache-2.0,
ported from commit `51df99a0`) as a plugin set of its own. It has two modes, chosen per model in the
profile:

| Mode | Model | Adapter | What it does |
|---|---|---|---|
| `flash-next` | Qwen3.8-Flash-Next IQR-V4 | alesha-pro's [Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next/tree/6dd1db3e9e66ae80e29cfc816f604cc0960e0cec) (`ckpt_final.safetensors` and `ckpt_final.json`, MIT) | Runs layers 16-31 again in extra passes (two passes by default), each with its own attention and recurrent state, and applies coda LoRAs on layers 32-39. Layers are numbered from zero. |
| `hc-cascade` | Qwen4-35B-A3B IQ4R-V4 with DFlash2 | 0xBakeer's [HC-Cascade v4.0](https://huggingface.co/0xBakeer/HC-Cascade-v4.0-Qwen4-35B-A3B/tree/445767e4) (Apache-2.0) | Refines the MoE router and adds a second expert hop during a chat completion's reasoning span. One card only. See [HC-CASCADE.md](HC-CASCADE.md). |

With `looper-mode: off`, or for any model without looper options, the engine runs the stock
program. Brilliance's own stock plugins are not changed by the port.

## How it is shipped

The Looper is a separate plugin home beside the stock one:

| Where | What |
|---|---|
| `share\radiance-looper\architectures\qwen4exp_fp8.dll` | The Looper's build of the Qwen4 / Flash-Next architecture plugin. It is built from the same source as the stock one, with the Looper's code compiled in. |
| `share\radiance-looper\kernels\loopk.dll` | The Looper's kernels: the LoRA shrink and expand, the cross-pass mixers and the HC-Cascade operators. |
| `share\radiance\` | The stock plugin home, unchanged. |

In a build tree the Looper's home is `build-win\hip\radiance_home_looper`. Both homes carry GPU code
for gfx1201 and gfx1200.

The engine searches the homes in `RADIANCE_HOME` (separated by `;`) in order, and a plugin found in
an earlier home shadows one of the same name in a later home. With the Looper's home first, its
`qwen4exp_fp8.dll` replaces the stock one, and `loopk.dll` is found. Every other plugin still comes
from the stock home.

## Starting a profile

`serve.ps1` handles the plugin home. When a profile sets any `looper-mode`, `looper-adapter` or
`looper-passes` option, it puts the Looper's home ahead of the stock one for that server and says
so in its startup lines. A profile without them runs exactly as before. The Desktop app starts
servers through `serve.ps1`, so it lists and starts Looper profiles the same way.

In Desktop, open **Models → All** and search for `looper` or `hc-cascade`. GPU launches require RDNA4.
The adapter is a download of its own. Each Looper profile says where it comes from, inside the
model's entry:

```yaml
        looper-adapter: D:/models/hf/alesha-pro/Looped-Qwen3.8-Flash-Next/ckpt_final.safetensors
        # brilliance-fetch-adapter: alesha-pro/Looped-Qwen3.8-Flash-Next 6dd1db3e9e66ae80e29cfc816f604cc0960e0cec ckpt_final.safetensors
```

When the `looper-adapter:` path is not there, `serve.ps1` looks for the file by that repository in
the model folders (`<folder>\<owner>\<repo>\<file>`: the download folder, the package's
`user\models` and `models`, and the folder the model is in) and uses the copy it finds.
`serve.ps1 <profile> -Fetch` downloads the adapter and its `.json` with the model, and the Desktop
app's download review offers the adapter alone when the model is already on the PC. Found nowhere, a
start stops and names the file. No profile edit is needed.

The Flash-Next presets use MTP drafting. With the adapter at revision `6dd1db3e`, the loader
can report nine unused `dflash_bridges` tensors. These belong to DFlash. If the warning names
other tensors, check that the adapter and its JSON file come from the same revision.

| Profile | Cards | Mode |
|---|---|---|
| `qwen4-35b-1card-df2-hc-cascade` | 1 | `hc-cascade` |
| `flashnext-2card-looper` | 2 (TP2, experts tiered with host memory) | `flash-next`, two passes |
| `flashnext-4card-looper` | 4 (TP4, every expert on the cards) | `flash-next`, two passes |

```powershell
.\serve.ps1 qwen4-35b-1card-df2-hc-cascade -Bus 3 -Advise   # the plan only; loads nothing
.\serve.ps1 qwen4-35b-1card-df2-hc-cascade -Bus 3
.\serve.ps1 flashnext-2card-looper -Bus 3,9
```

To start `radiance.exe` yourself, name both homes, the Looper's first:

```powershell
$env:RADIANCE_HOME = "$PWD\share\radiance-looper;$PWD\share\radiance"
.\bin\radiance.exe --config my-looper.yaml
```

## The options

They go in a model entry, under `plugin-options: qwen4exp_fp8:`.

```yaml
models:
  qwen3.8-next-flash:
    model: D:/models/hf/StillDeadcode/qwen3.8-next-flash-iqr-v4/qwen3.8-next-flash-iqr-v4.rad
    tp: 2
    plugin-options:
      qwen4exp_fp8:
        looper-mode: flash-next
        looper-adapter: D:/models/hf/alesha-pro/Looped-Qwen3.8-Flash-Next/ckpt_final.safetensors
        looper-passes: 2
```

| Option | Values | Meaning |
|---|---|---|
| `looper-mode` | `off`, `flash-next`, `hc-cascade`, `auto` | The mode. `off` is the stock program. `auto` reads the older environment variables below. |
| `looper-adapter` | a path | The selected mode's `.safetensors` file. Keep its same-stem `.json` beside it. |
| `looper-passes` | 1 to 8 (default 2) | Flash-Next passes over the looped layers. HC-Cascade uses a fixed schedule. |

The older environment interface still works with `looper-mode: auto` (or no option at all):
`RADIANCE_LOOP_ADAPTER` with `RADIANCE_LOOP_PASSES` selects Flash-Next, and
`RADIANCE_HC_CASCADE_ADAPTER` selects HC-Cascade. Set either one to `off` for the stock program.

The startup log reports the adapter, the pass count and the layer range on each rank.

## One plugin set a process

A process loads one `qwen4exp_fp8.dll`. With the Looper's home first, every Qwen4 and Flash-Next
model in that process uses the Looper's build. This has some consequences:

- **A profile that mixes a Looper model with a stock Qwen4 or Flash-Next model does not start.**
  The Looper's build refuses a model that sets no `looper-mode` (and has no Looper environment
  variable), with a message naming the fix: set `looper-mode: off` for that model, or serve it from
  another process. A model with `looper-mode: off` serves the stock program from the Looper's
  build.
- **A Looper profile started without the Looper's home is refused** before anything loads: the stock
  plugin declares no options, so the engine reports that `qwen4exp_fp8` is not a plugin that
  declares options. `serve.ps1` instead stops with a message if the package has no
  `share\radiance-looper`.
- **The Desktop Sandbox leaves out the Looper profiles.** Its one process serves every other shipped
  profile with the stock plugins. Start a Looper profile on its own.
- Models of other architectures in the same process are not affected: they use their stock plugins
  as usual.

## Limits

- HC-Cascade runs on one card (TP1) only.
- The Looper does not run under `RADIANCE_PIPE_STAGE` (the two-process pipeline prototype); a load
  with both is refused.
- With the loop on, the two-card pipelined host path is off, so a two-card Looper profile decodes
  without it.
- Speed: every looped pass is another trip through layers 16-31, and HC-Cascade commits each
  reasoning step before issuing the next. Brilliance has not measured either on Windows.

## How the port fits the engine

Both stock and Looper DLLs use Radiance ABI 51 and Brilliance Windows SDK ABI 2.
The original Looper fork also calls its ABI 51, but adds a field to `RadBatch`. Its binaries
are incompatible with Brilliance. Use both DLLs from the same Brilliance package.

Brilliance exposes the reasoning mask through two host functions in `abi/rad_reasoning_rows.h`.
A plugin requests it at declaration with
`rad_declare_reasoning_rows`, and reads it for the pass being issued with
`rad_batch_reasoning_rows`. Only a program that asked for it pays anything, and a pass that reads
the mask is never recorded for replay.

The Looper's hooks in the shared MoE, attention and Gated DeltaNet blocks, and its code in
`qwen4exp_fp8.cpp`, are compiled only into the Looper's build (`RAD_LOOP_HOOKS`,
`RAD_QWEN4EXP_LOOP`). The host suite checks that this is true:

- `loop_stock_source` preprocesses the stock `qwen4exp_fp8.cpp` as the build compiles it, and the
  same tree with every `RAD_LOOP(...)` site and hook include removed, and requires the same text on
  the same line numbers. It also requires the Looper's include files to be empty in the stock build.
  (Until 2026-12-12 it compared with the commit before the port. That proof held once, and any later
  change to a shared header failed it.)
- `loop_graph_fingerprint` hashes every op, buffer and weight the plugin declares and every issue
  of five step kinds, for the Flash-Next and Qwen4-35B geometries at one, two and four ranks. The
  stock plugin before Looper was re-enabled, the stock plugin now, and the Looper's build with `looper-mode` off
  must give the same text. The same goes for the Looper's build with an adapter at one pass and no
  LoRA terms, when the adapter files are present.
- `loop_graph_test` covers the Looper's graph: pass counts, LoRA sites, the cascade's operators and
  the refusals.

## What the Looper's authors verified

The Looper's README reports Flash-Next verified on four Radeon AI PRO R9700 cards with the
checkpoints above, two loop passes, an int8 KV cache and MTP depth 3, on Linux. The adapter was
active on all four ranks, and a chat completion returned separate reasoning and answer fields. The
n-gram table used about 48 GiB of pinned system memory with `ngram-placement: ram` (source:
Radiance-Looper `docs/LOOP.md` at `51df99a0`). Brilliance's profiles use `ngram-placement: disk`.

## Credits

- **alesha-pro**: the looped Qwen3.8-Flash-Next adapter and its training.
- **0xBakeer**: HC-Cascade v4.0 for Qwen4-35B-A3B and its reference implementation.
- **StillDeadcode**: the Qwen3.8-Flash-Next and Qwen4-35B-A3B IQR containers, and Radiance.
- **The Radiance contributors**, whose engine the Looper and Brilliance build on.
- **RadixArk**: the DFlash2 drafter in the Qwen4-35B-A3B container.
- **Radiance Looper** (adamczhang/Radiance-Looper): the port's source.
