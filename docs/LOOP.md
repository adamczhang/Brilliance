# Choose a Looper adapter

**Preview on RDNA4.** Choose by base model. Flash-Next spends more memory and
compute on repeated layers. HC-Cascade adds work only while Qwen4 is reasoning.
Both run through the Radiance provider in Full and Server.

| Base model | Profile | What you get |
|---|---|---|
| Qwen3.8-Flash-Next IQR-V4 on two cards | `flashnext-2card-looper` | Two passes, four 32,768-token slots and a 16 GiB pinned expert pool |
| Same file on four cards | `flashnext-4card-looper` | The same passes and slots with all routed experts in VRAM |
| Qwen4-35B-A3B IQ4R-V4 with DFlash2 on one card | `qwen4-35b-1card-df2-hc-cascade` | Four 200,000-token slots and a second expert hop during reasoning. See [HC-Cascade](HC-CASCADE.md) for setup and a chat check. |

For ordinary inference choose `flashnext-2card`, `flashnext-4card` or
`qwen4-35b-1card-df2`. To isolate the effect of an adapter, [turn it off in
a copy of its profile](#the-options). Switching to a different preset also
changes settings such as context length or drafting.

## Starting a profile

In Full, open **Models** and search local profiles for `looper` or `hc-cascade`.
Review the downloads. If you already have the base model, Desktop can offer
just the missing adapter. Start the profile on its own, outside Sandbox.

In either edition, run one of these commands in PowerShell from the package
folder. Replace the example bus numbers with the PCI buses of your cards.
`-Fetch` gets missing files and starts the server. For a fit estimate with
local files, replace `-Fetch` with `-Advise`. It plans without loading weights.

```powershell
& ".\Brilliance Server.cmd" flashnext-2card-looper -Bus 3,9 -Fetch
& ".\Brilliance Server.cmd" flashnext-4card-looper -Fetch
& ".\Brilliance Server.cmd" qwen4-35b-1card-df2-hc-cascade -Bus 3 -Fetch
```

For Flash-Next, look for `qwen4exp loop: rank` on each worker, the adapter
path, `T=2` and the layer range. Use `qwen3.8-next-flash` as the chat model
ID. For Qwen4, look for `HC-Cascade v4 active for Qwen4 reasoning rows (TP1)`
and use `qwen4-35b-a3b`. Check `/v1/models` if you renamed the model.

### Match the files

Built-in profiles resolve `brl://hf/` under your model folder. Keep the adapter
weights and matching JSON together under the adapter's own repository folder.
If the startup log says
`is not there; using ...`, the launcher found a replacement at the path that
follows. If the load still fails, check the next error in the startup log.

- Both Flash-Next profiles use [StillDeadcode's IQR-V4 container](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4/tree/679c943216e5a33da5f458b5da378586219e874b)
  and [alesha-pro's MIT adapter](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next/tree/6dd1db3e9e66ae80e29cfc816f604cc0960e0cec).
  Keep `ckpt_final.safetensors` and `ckpt_final.json` together.
  This revision can report nine unused `dflash_bridges` tensors. They belong
  to DFlash. Both presets use MTP. For other unused tensors, check the revision
  of both files.
- Qwen4 uses [davetha's DFlash2 container and 0xBakeer's Apache-2.0 adapter](HC-CASCADE.md#starting-it).
  Each precision has its own JSON file.
- For a manual install, set `looper-adapter` to the local weights or store
  both files under `<model root>\<owner>\<repository>\`. If the configured
  path is missing, the launcher uses the repository in `# brilliance-fetch-adapter`
  to search the download store, `user\models`, `models` and the model roots
  inferred from the configured and resolved paths. Keep the fetch line in
  the model entry when you copy a profile. A failed lookup names the missing file.

## The options

Edit a copy of the profile. This example belongs inside the Flash-Next model
entry under `models`. Replace the path with your own.

```yaml
    plugin-options:
      qwen4exp_fp8:
        looper-mode: flash-next
        looper-adapter: C:/models/alesha-pro/Looped-Qwen3.8-Flash-Next/ckpt_final.safetensors
        # brilliance-fetch-adapter: alesha-pro/Looped-Qwen3.8-Flash-Next 6dd1db3e9e66ae80e29cfc816f604cc0960e0cec ckpt_final.safetensors
        looper-passes: 2
```

| Goal | Set under `qwen4exp_fp8` |
|---|---|
| Repeat Flash-Next layers | `looper-mode: flash-next` and `looper-adapter`. `looper-passes` counts **total** passes, from 1 to 8, default 2. |
| Refine Qwen4 reasoning | `looper-mode: hc-cascade` and `looper-adapter`. The schedule is fixed. |
| Compare with the base graph | `looper-mode: off`. Keep the rest of the profile the same and reload. One pass also uses the base graph unless the developer override `RADIANCE_LOOP_ONEPASS=1` is set. |
| Use the legacy environment | `looper-mode: auto` with no YAML adapter. Set just one adapter variable as described below. |

In the Looper build, `auto` is the default. Set `RADIANCE_LOOP_ADAPTER`
and optionally `RADIANCE_LOOP_PASSES` for Flash-Next, or
`RADIANCE_HC_CASCADE_ADAPTER` for Qwen4. Two active paths conflict. With
neither active, explicitly setting an adapter variable to `off` or `none`
selects the base graph. Keep the mode line so the launcher selects Looper.

## Limits

Flash-Next repeats layers 16–31 with separate attention and recurrent state
for each pass. It also applies low-rank adapters to layers 32–39. Layer
numbers start at zero. Extra passes require more KV cache. Both presets use
int8 KV, three MTP drafts and `ngram-placement: disk`. Use `-Advise` before
increasing context or passes.

HC-Cascade requires one card. Both modes refuse calibration and the two-stage
`RADIANCE_PIPE_STAGE` pipeline. Flash-Next looping also disables the two-card
pipelined host path. Sandbox excludes profiles that require this separate
plugin home.

## One plugin set a process

A process loads one copy of `qwen4exp_fp8.dll`. Any Looper option selects
the Looper build for **every** model using that DLL in the process.
Give each such model a mode. For an ordinary model set `looper-mode: off`
or serve it separately. With no mode or environment choice, the Looper
build refuses that model. Other architectures keep their own plugins.

## How it is shipped

The launcher puts `share\radiance-looper` before `share\radiance`.
The first home supplies `architectures\qwen4exp_fp8.dll` and
`kernels\loopk.dll` for mixing, low-rank updates and cascade operations.
The second supplies the remaining plugins. A missing home or an error about
undeclared Looper options usually means the wrong DLL loaded. Check
`RADIANCE_HOME` and extract the complete package if a file is missing.

For direct engine use, run from the active package folder (`current` after
an update) with local paths in your YAML. Use a fresh PowerShell session
so the search order applies only there. Include `loopk` in any explicit
`kernels` list. The packaged launcher adds it automatically.

```powershell
$env:RADIANCE_HOME = "$PWD\share\radiance-looper;$PWD\share\radiance"
.\bin\radiance.exe --config .\my-looper.yaml
```

## How the port fits the engine

Use both DLLs from one package. Brilliance uses Radiance ABI 54 and Windows
SDK ABI 2. The original fork changed `RadBatch` under ABI 51, so its binaries
are incompatible. In a HIP build the separate home is
`build-win\hip\radiance_home_looper`. Both homes target gfx1201 and gfx1200.

Brilliance exposes reasoning rows through `abi/rad_reasoning_rows.h`.
A plugin calls `rad_declare_reasoning_rows` at declaration and
`rad_batch_reasoning_rows` per pass. Passes that read the mask skip replay.
Only the Looper build enables `RAD_LOOP_HOOKS` and `RAD_QWEN4EXP_LOOP`.

The host checks cover three different risks. `loop_stock_source` compares
preprocessed stock code with all hook sites stripped from the same source.
This replaced the original comparison with a frozen pre-port revision.
`loop_graph_fingerprint` compares declarations and five step types for both
model geometries on one, two and four ranks, including Looper off and,
when available, one pass without LoRA terms. `loop_graph_test` checks pass
counts, adapter sites, cascade operators and invalid combinations.

## What the Looper's authors verified

The Brilliance 3 profile review checked planning for all three presets.
Earlier Windows chat checks covered four-card Flash-Next and both HC-Cascade
precisions. There is no Windows speed result for these adapters on the card.

Separately, [Radiance Looper's Linux report](https://github.com/adamczhang/Radiance-Looper/blob/51df99a0/docs/LOOP.md)
verified Flash-Next on four Radeon AI PRO R9700s with two passes, int8 KV
and MTP depth 3. All ranks used the adapter and chat returned separate
reasoning and answer fields. That run used about 48 GiB of pinned RAM for
the n-gram table with `ngram-placement: ram`.

## Credits

Brilliance ports Adam Zhang's [Radiance Looper](https://github.com/adamczhang/Radiance-Looper/tree/51df99a0)
(Apache-2.0) on StillDeadcode and the Radiance contributors' engine.
StillDeadcode provided the IQR containers for the original work, alesha-pro
trained the Flash-Next adapter, 0xBakeer developed HC-Cascade v4.0 and its
reference implementation, and RadixArk provided the DFlash2 drafter.

Back to Models · Open `docs\SUPPORT.md` offline or [read Models online](https://github.com/adamczhang/Brilliance/blob/main/win/SUPPORT.md).
