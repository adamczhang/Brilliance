# Checking Brilliance on an RX 9060 (gfx1200) card

Brilliance's GPU code is built for two chips: gfx1201 (Radeon AI PRO R9700, RX 9070 series) and gfx1200
(Radeon RX 9060 series), in the same package; the engine loads the code for the card it finds. The
gfx1200 part is a preview: the maintainers have no gfx1200 card, so it has not been tested by them; it
has been community-tested on an RX 9060 XT. RX 9060 cards have 16 GB or less, so they fit small models
only (start with `minicpm5-2b-1card`). This page is a short functional check of the package on your
card. It takes about ten minutes. You, or a coding agent you
point at this file, can follow it step by step. At the end it writes one report that you can attach to a
GitHub issue, so the next release can say what works on these cards.

## For a coding agent: the rules

Follow these exactly. They keep the check safe for the card and the machine.

- **Run only what this page says**, in this order, from the unzipped package folder. Use the kit script
  (`tools\validate-gfx1200.ps1`); do not run the test programs by other means.
- **Never run `r4d_selftest` without `--case <name>`.** Its default catalogue starts many test processes
  on the card at once and can crash the graphics driver. Never pass `--catalogue`, `-Full`, a timing mode or
  `--jobs`. The kit runs only named cases, one at a time, and checks each with `--which` first.
- **One GPU process per card.** Stop every other Brilliance server, model app or game that uses the card
  before you start. The kit refuses to start while a `radiance`, `r4d_selftest` or `device_test` process is
  running.
- **Never end a GPU process by force** (Task Manager's End task, `Stop-Process`, `taskkill`). Servers stop
  with Ctrl-Break through `tools\stop-server.ps1`, which the kit uses. If a process does not end, leave it,
  tell the user, and suggest a restart of Windows.
- **Ask the user before any download.** The kit downloads nothing. The model step needs one file
  (step 2); ask before fetching it, naming its size (3.04 GiB).
- **Never post anything yourself.** The kit prints a link and a `gh issue create` command; the user reads
  the report and files it.
- **Do not change** environment variables such as `BRILLIANCE_PIN_LIMIT_GIB`, the driver's settings or the
  profiles for this check.
- Run PowerShell commands hidden or in the current console; do not open new windows.

## 1. Before you start

- Windows 11, and the current AMD Adrenalin driver.
- Unzip the package into a short folder you can write to, for example `C:\Brilliance`.
- Open PowerShell in that folder.
- Close other programs that use the card (games, other AI apps, another Brilliance).

## 2. The model file (optional, but please include it)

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

Without the file the kit still runs the card checks and marks the model steps "skip".

## 3. Run the kit

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File tools\validate-gfx1200.ps1 -Model "C:\path\to\minicpm5-2b-iq8r.rad"
```

- With more than one discrete card, add `-Bus <n>`: the card's PCI bus as Device Manager shows it
  (Properties, Location: "PCI bus 3" is `-Bus 3`).
- If port 8000 is taken, add `-Port <free port>`.
- The report and the logs go to `user\validation\<date-time>\` in the package (`-Out` changes it).

It prints one `RESULT <step> pass|fail|skip` line per step:

| Step | What it checks |
|---|---|
| preflight | the package, Windows, the driver; nothing else is running on the card |
| cards | the HIP runtime sees the card, on which PCI bus |
| target | the card reports gfx1200 and every GPU kernel library in the package is built for it |
| device_test | the device layer on the card: memory, copies, streams and events (`bin\device_test.exe`) |
| selftest | 19 named kernel cases on the card, one process at a time: the ten `attn_prefill_h256` rows, then norms, GEMMs, embedding, attention, routing and logits |
| model | `serve.ps1 minicpm5-2b-1card` starts on the card in the background and answers `/health` |
| chat | one chat request gets an answer |
| stop | Ctrl-Break stops the server cleanly (`radiance exit status 0`) |

**If the package is not built for the card, the kit stops at the target step** (exit status 2) and runs
nothing else on it: the package's GPU code runs on gfx1201 and gfx1200 only. **On a gfx1201 card**
(Radeon AI PRO R9700, RX 9070 series) the kit says it is meant for RX 9060 owners, runs the same steps as
a general check of the package on that card, and offers no issue: it is not a gfx1200 result.

Exit status: 0 every step that ran passed, 1 a step failed, 2 the package is not built for the card, 3 the kit refused
to start (another process running, no card, a wrong argument), 4 a test process did not end in time and
was left running.

## 4. Read the report, then file it

The kit writes `report.md` with the results, the system details (GPU, driver, Windows build, package
version, CPU, RAM) and short log excerpts. It replaces personal paths, your user and computer names,
e-mail and IP addresses, and anything shaped like a token or key. **Read it before you share it**, and
remove anything else you would rather not post.

Then file it. The kit prints both ways:

- **A link** to a new issue on github.com/adamczhang/Brilliance with the "gfx1200 validation" form
  partly filled in. Paste the whole `report.md` into the form's Report field and submit.
- **Or the GitHub CLI**, if it is installed and signed in:

  ```powershell
  gh issue create --repo adamczhang/Brilliance --title "gfx1200 validation: PASS on <GPU>, Brilliance <version>" --body-file "<the report.md path>"
  ```

A failing report is as useful as a passing one. If something went wrong outside the kit (a driver
reset, a black screen, a hang), say so in the issue as well, with what you were doing at the time.
