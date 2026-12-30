# Checking Brilliance on an RX 9060 or RX 9070 card (RDNA4)

Use **Full** to check one card and save a local `report.md`. Both editions can serve
models on these Preview cards. Only Full includes the validation scripts and device test.

The card checks need no model or download. To check that a model loads, answers
a chat request and stops cleanly, give the kit a local model file. Allow about
10 minutes for the check or about 20 with Qwen4, plus any download time.

| Card | GPU target | What to try |
|---|---|---|
| RX 9060 series, 8 GB | `gfx1200` | MiniCPM5-2B only |
| RX 9060 or RX 9070 series, 16 GB | `gfx1200` or `gfx1201` respectively | MiniCPM5-2B first, then Qwen4-35B-A3B with at least 32 GB of system RAM |

The maintainers test on 32 GB Radeon AI PRO R9700 cards (`gfx1201`). Community
reports include the RX 9060 XT with [0.4.5](https://github.com/adamczhang/Brilliance/issues/20)
and [2026.12.18-r2 with Qwen4](https://github.com/adamczhang/Brilliance/issues/47),
and the RX 9070 XT with [2026.12.20 and MiniCPM](https://github.com/adamczhang/Brilliance/issues/51).

## For a coding agent, the rules

- Follow this guide in order. Use only the kit for testing, in the current console
  or hidden. Leave the driver, profiles, environment and `BRILLIANCE_PIN_LIMIT_GIB` alone.
- Keep **one GPU process per card**. Leave the process check enabled.
- Never run `r4d_selftest` yourself. The kit verifies `--case <name>` with `--which`
  and runs one case at a time. The default catalogue can crash the driver.
  Avoid `--catalogue`, `-Full`, timing modes and `--jobs`.
- Never force a GPU process to end. If one stays running, leave it alone, tell
  the user and follow the recovery instructions below.
- Ask before each download. Name the file, source and size. Leave the report
  for the user to review and submit. Never post it yourself.

## 1. Before you start

1. Use Windows 11 with a current AMD Adrenalin driver. Extract the verified Full
   ZIP to a short, writable path such as `C:\Brilliance`. Open PowerShell in the
   folder containing `MANIFEST.json` and `tools\validate-rdna4.ps1`. After an
   update, use the active `current` folder.
2. Stop other servers normally. Close games and other apps using the card.
   The kit checks for `radiance`, `r4d_selftest`, `device_test`, `rad-info` and
   `rad-kbench` anywhere on the PC. It cannot detect every GPU user.
3. With multiple discrete cards, find the decimal PCI bus under **Device Manager
   → Display adapters → Properties → Location**. Add `-Bus 3` to the kit command
   for PCI bus 3. For model checks, leave port 8000 free or choose another free
   loopback port with `-Port 8001`.

For the original 0.4.5 ZIP only, use **Properties → Unblock** on the verified ZIP
before extraction. A hidden security prompt could stall that version's model
check ([issue #22](https://github.com/adamczhang/Brilliance/issues/22)).

## 2. The model files (optional, but please include them)

[Skip to the card check](#3-run-the-kit) if you have no model files. If you
already have either file, use its full path in step 3.

For a new download, choose the matching preview below. `-Plan` contacts Hugging
Face for metadata and shows the destination and size. To download, repeat the
command without `-Plan` after approval. The fetcher resumes partial transfers
and checks the download against its SHA-256. Use the path it prints as verified.

**MiniCPM5-2B IQ8R** uses `minicpm5-2b-iq8r.rad` (3.04 GiB) from StillDeadcode.

```powershell
.\runtime\python\python.exe -I -B engine\manage.py hfget StillDeadcode/minicpm5-2b-iq8r `
    -Rev 5fdbcc99560829da68659bf4fa6cbf1f356ccfc1 -Only minicpm5-2b-iq8r.rad -Plan
```

**Qwen4-35B-A3B IQ4R-V4 with DFlash2** uses `qwen4-35b-a3b-iq4r-v4-df2.rad`
(39.85 GiB) from davetha. The 16 GB profile budgets 14 GiB of VRAM including
what the desktop already uses. It pins about 10.9 GiB of system RAM and needs
additional memory during startup. Close GPU-heavy apps before loading it.

```powershell
.\runtime\python\python.exe -I -B engine\manage.py hfget davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2 `
    -Rev 7cec5d629cdc6d933266bef30302212e95e1ba53 -Only qwen4-35b-a3b-iq4r-v4-df2.rad -Plan
```

## 3. Run the kit

For the card alone, run this command.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\validate-rdna4.ps1
```

To include a model, add its option to that command. Replace the example paths
with your own. You can use either option alone or both together.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\validate-rdna4.ps1 `
    -Model "C:\Models\minicpm5-2b-iq8r.rad" `
    -Qwen4Model "C:\Models\qwen4-35b-a3b-iq4r-v4-df2.rad"
```

Omit `-Qwen4Model` below 16 GB of VRAM or 32 GB of system RAM. The kit skips
Qwen4 if Windows reports less than 15.5 GiB of VRAM or 29.5 GiB of visible
system RAM. If VRAM is unknown, check the card size yourself.

The model checks bind to `127.0.0.1` and use a temporary private key for each
server. They leave your saved network settings unchanged. If the first server
fails to start or stop cleanly, the kit skips the second model. Check the
report before retrying.

Each `RESULT <step> pass|fail|skip` line tells you how far the check got.
**PASS covers only the steps that ran.** Check for skips before reporting a model result.

| Step | What a pass means |
|---|---|
| `preflight`, `cards` | The kit recorded system details and selected a HIP device by PCI bus. It reports VRAM usage when available. |
| `target` | The card matches the package targets. The kit loads stock and KTQ plugins separately and checks the paths and declared targets of the KTQ libraries. This step checks registration only. It does not run a KTQ model. |
| `device_test` | Device memory, copies, streams and events worked. Exit 77 skips this step when no card is usable. |
| `selftest` | All 19 named cases passed, including the ten `attn_prefill_h256` cases. |
| `model`, `chat`, `stop` | `minicpm5-2b-1card` answered `/health`, returned nonempty text and exited with `radiance exit status 0` after Ctrl-Break. |
| `qwen4_model`, `qwen4_chat`, `qwen4_stop` | The same checks ran with `qwen4-35b-1card-16g`. |

The chat asks for the capital of France. Read the answer in the report.
An answer that omits Paris can still pass.

| Exit code | What to do |
|---|---|
| 0 | Review passes and skips. |
| 1 | Read the failed step and log excerpts. For a script or file error, check the console first. A report may be missing. |
| 2 | Stop here. The package lacks code for this card. The kit stops before the device and model tests. |
| 3 | Close conflicting programs normally or check the selected PCI bus. |
| 4 | A child process exceeded its time limit (20 minutes by default) and may still be running. Wait before doing anything else. |

If a server stays alive after a failed stop, use `tools\stop-server.ps1` with
`-ProcessId` and the reported server PID to retry Ctrl-Break. Never use End task,
`Stop-Process` or `taskkill`. If a process stays stuck, save your work and restart
Windows before retrying. After a driver reset, stop GPU work and restart Windows.

## 4. Read the report, then file it

Open `report.md` in `user\validation\<date-time>\` under the active package.
The kit prints the folder. Use `-Out` with a new, empty folder to choose another
location. Keep the raw logs private.

The report includes hardware, driver and Windows details, package version,
results, chat answers and log excerpts. The kit masks common paths, account and
computer names, email addresses, many IPv4 addresses and recognizable secrets.
Read the entire report and remove any remaining private details.

For either a pass or a failure, review the printed link before opening it.
It includes system details and a result summary. Open the **gfx1200 validation**
form for an RX 9060 or **RX 9070 validation** for an RX 9070. Paste the reviewed
text into **Report**, describe any hang, black screen or driver reset, and submit.
Alternatively, the printed `gh issue create` command posts the file directly
when you run it with a signed-in GitHub CLI. Check that it points to the reviewed
copy. GitHub issues are public.

The kit posts nothing. A Radeon AI PRO run is a local package check and has no
consumer issue form. The [0.4.5 script name](VALIDATE-GFX1200.md) still works.

Back to Models · Open `docs\SUPPORT.md` offline or [read Models online](https://github.com/adamczhang/Brilliance/blob/main/win/SUPPORT.md).
