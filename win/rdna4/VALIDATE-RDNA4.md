# Checking Brilliance on an RX 9060 or RX 9070 card (RDNA4)

Brilliance's GPU code is built for two chips, in the same package: gfx1201 (Radeon AI PRO R9700 and the
RX 9070 series) and gfx1200 (the RX 9060 series). The engine loads the code for the card it finds. The
maintainers run it on 32 GB Radeon AI PRO R9700 cards only. Both consumer families are a preview:

- **RX 9060 series (gfx1200):** not run by the maintainers; community-tested on an RX 9060 XT.
- **RX 9070 series (gfx1201):** the same GPU code as the R9700, but not run by the maintainers on an
  RX 9070, and these cards have 16 GB instead of 32.

This page is a short functional check of the package on your card. It takes about ten minutes, or
about twenty with the optional Qwen4-35B step. You, or a coding agent you point at this file, can
follow it step by step. At the end it writes one report that you can attach to a GitHub issue, so
the next release can say what works on these cards.

**Which models fit a 16 GB card:** the README's "16 GB cards" table. Start with MiniCPM5-2B
(`minicpm5-2b-1card`), the kit's smoke test, then Qwen4-35B-A3B (`qwen4-35b-1card-16g`), the
recommended model for 16 GB cards. An 8 GB RX 9060 runs MiniCPM5-2B only.

## For a coding agent: the rules

Follow these exactly. They keep the check safe for the card and the machine.

- **Run only what this page says**, in this order, from the unzipped package folder. Use the kit script
  (`tools\validate-rdna4.ps1`); do not run the test programs by other means.
- **Never run `r4d_selftest` without `--case <name>`.** Its default catalogue starts many test processes
  on the card at once and can crash the graphics driver. Never pass `--catalogue`, `-Full`, a timing mode or
  `--jobs`. The kit runs only named cases, one at a time, and checks each with `--which` first.
- **One GPU process per card.** Stop every other Brilliance server, model app or game that uses the card
  before you start. The kit refuses to start while a `radiance`, `r4d_selftest` or `device_test` process is
  running.
- **Never end a GPU process by force** (Task Manager's End task, `Stop-Process`, `taskkill`). Servers stop
  with Ctrl-Break through `tools\stop-server.ps1`, which the kit uses. If a process does not end, leave it,
  tell the user, and suggest a restart of Windows.
- **Ask the user before any download.** The kit downloads nothing. The model steps need one file
  each (step 2); ask before fetching either, naming its size (3.04 GiB, 39.85 GiB).
- **Never post anything yourself.** The kit prints a link and a `gh issue create` command; the user reads
  the report and files it.
- **Do not change** environment variables such as `BRILLIANCE_PIN_LIMIT_GIB`, the driver's settings or the
  profiles for this check.
- Run PowerShell commands hidden or in the current console; do not open new windows.

## 1. Before you start

- Windows 11, and the current AMD Adrenalin driver.
- Unzip the package into a short folder you can write to, for example `C:\Brilliance`.
  With the 0.4.5 package, unblock the downloaded ZIP first (right-click it, Properties, tick Unblock,
  then unzip). Without that, 0.4.5's model step stalls on a hidden Windows security warning (issue #22).
  Later packages don't need this.
- Open PowerShell in that folder.
- Close other programs that use the card (games, other AI apps, another Brilliance).

## 2. The model files (optional, but please include them)

The model step loads MiniCPM5-2B IQ8R, the starter model, on the card and sends it one chat message. It
needs `minicpm5-2b-iq8r.rad` (3.04 GiB, from StillDeadcode/minicpm5-2b-iq8r on Hugging Face). If you
already have it, note its full path. If not, and the user agrees to the download, fetch it with the
package's own fetcher (`libexec\brilliance\hfget.ps1`), which shows the file and its size first, resumes a
cut transfer and checks the SHA-256. It only downloads; it starts nothing:

```powershell
$dest = Join-Path $env:LOCALAPPDATA 'radiance\hf\StillDeadcode\minicpm5-2b-iq8r'
powershell -NoProfile -ExecutionPolicy Bypass -File libexec\brilliance\hfget.ps1 StillDeadcode/minicpm5-2b-iq8r $dest main minicpm5-2b-iq8r.rad -Plan
```

`-Plan` prints what it would fetch and transfers nothing. Run the same line without `-Plan` to download.
The file is then `$dest\minicpm5-2b-iq8r.rad`, the folder `serve.ps1 minicpm5-2b-1card -Fetch` uses by default.

**On a 16 GB card, Qwen4-35B-A3B as well.** The qwen4 steps load `qwen4-35b-1card-16g`, the recommended
model for 16 GB cards, and send it one chat message. They need `qwen4-35b-a3b-iq4r-v4-df2.rad`
(39.85 GiB, from davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2) and a machine with 32 GB of RAM or
more: the profile pins about 10.9 GiB of system RAM, within the 11.8-12.2 GiB Windows lets one process
plan on a 32 GB PC. Ask the user before this download as well:

```powershell
$dest4 = Join-Path $env:LOCALAPPDATA 'radiance\hf\davetha\Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2'
powershell -NoProfile -ExecutionPolicy Bypass -File libexec\brilliance\hfget.ps1 davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2 $dest4 7cec5d629cdc6d933266bef30302212e95e1ba53 qwen4-35b-a3b-iq4r-v4-df2.rad -Plan
```

Without the files the kit still runs the card checks and marks the model steps "skip".

## 3. Run the kit

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File tools\validate-rdna4.ps1 -Model "C:\path\to\minicpm5-2b-iq8r.rad" -Qwen4Model "C:\path\to\qwen4-35b-a3b-iq4r-v4-df2.rad"
```

Leave out `-Qwen4Model` on an 8 GB card, or without the file. `tools\validate-gfx1200.ps1`, the kit's
0.4.5 name, runs the same script with the same arguments.

- With more than one discrete card, add `-Bus <n>`: the card's PCI bus as Device Manager shows it
  (Properties, Location: "PCI bus 3" is `-Bus 3`).
- If port 8000 is taken, add `-Port <free port>`.
- The report and the logs go to `user\validation\<date-time>\` in the package (`-Out` changes it).

It prints one `RESULT <step> pass|fail|skip` line per step:

| Step | What it checks |
|---|---|
| preflight | the package, Windows, the driver; nothing else is running on the card |
| cards | the HIP runtime sees the card, on which PCI bus; its name, its VRAM, and how much of it the desktop and other programs already use |
| target | the card reports gfx1200 or gfx1201 and each GPU kernel library declares all architectures in the package manifest |
| device_test | the device layer on the card: memory, copies, streams and events (`bin\device_test.exe`) |
| selftest | 19 named kernel cases on the card, one process at a time: the ten `attn_prefill_h256` rows, then norms, GEMMs, embedding, attention, routing and logits |
| model | `serve.ps1 minicpm5-2b-1card` starts on the card in the background and answers `/health` |
| chat | one chat request gets an answer |
| stop | Ctrl-Break stops the server cleanly (`radiance exit status 0`) |
| qwen4_model, qwen4_chat, qwen4_stop | the same for `qwen4-35b-1card-16g` (Qwen4-35B-A3B on a 16 GB card); skipped without `-Qwen4Model`, on a card under 16 GB, and with less than 32 GB of RAM |

**If the package is not built for the card, the kit stops at the target step** (exit status 2) and runs
nothing else on it: the package's GPU code runs on gfx1201 and gfx1200 only. An RX 9060 series card
(gfx1200) and an RX 9070 series card (gfx1201) are the results to file. **On a Radeon AI PRO card**
(R9700), the maintainers' own, the kit runs the same steps as a general check of the package and
offers no issue.

**If this card also drives your monitors,** the desktop and open programs hold part of its memory; the
kit prints how much before it starts anything. `qwen4-35b-1card-16g` holds the card to 14 GiB in all,
counting that share. Close GPU-heavy apps (games, video, other AI apps) first; lower `gpu-memory-mib`
in the profile if loading fails.

Exit status: 0 every step that ran passed, 1 a step failed, 2 the package is not built for the card, 3 the kit refused
to start (another process running, no card, a wrong argument), 4 a test process did not end in time and
was left running.

## 4. Read the report, then file it

The kit writes `report.md` with the results, the system details (GPU, driver, Windows build, package
version, CPU, RAM) and short log excerpts. It replaces personal paths, your user and computer names,
e-mail and IP addresses, and anything shaped like a token or key. **Read it before you share it**, and
remove anything else you would rather not post.

Then file it. The kit prints both ways:

- **A link** to a new issue on github.com/adamczhang/Brilliance with the form for your card ("gfx1200
  validation" for an RX 9060, "RX 9070 validation" for an RX 9070) partly filled in. Paste the whole
  `report.md` into the form's Report field and submit.
- **Or the GitHub CLI**, if it is installed and signed in:

  ```powershell
  gh issue create --repo adamczhang/Brilliance --title "RX 9070 validation: PASS on <GPU>, Brilliance <version>" --body-file "<the report.md path>"
  ```

A failing report is as useful as a passing one. If something went wrong outside the kit (a driver
reset, a black screen, a hang), say so in the issue as well, with what you were doing at the time.
