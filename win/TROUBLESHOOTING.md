# Troubleshooting Brilliance on Windows

| What happened? | Where to start |
|---|---|
| Desktop will not open or cannot find an engine | [Check the installation](#desktop-will-not-open-or-connect) |
| A download stopped or the server never started | [Find the first error](#a-model-will-not-load) or [check the current settings](#check-the-current-settings) |
| A load ran out of memory or reduced the limits | [Check RAM and VRAM](#memory-and-context-limits) |
| A client cannot connect or gets an HTTP error | [Check the listener and credentials](#client-connection-errors) |
| Replies differ or a feature fails | [Check the output](#unexpected-results) and [known issues](#known-issues) |
| A server stopped responding or the driver reset | [Handle a stall or crash](#stalls-and-crashes) |
| You need a log or want to report a bug | [Find the files](#find-the-files), [prepare a report](#prepare-and-attach-on-github) and [review it for privacy](#privacy-review) |
| You want to update, repair or change editions | [Updates and recovery](#updates-and-recovery) |

## Common problems

### Desktop will not open or connect

- **Windows reports a long filename or a path error.** Quit Desktop and use a short,
  writable folder such as `C:\Brilliance`. Keep the entire extracted path within
  146 characters, including the drive and room for `\versions\<version>`. Count
  characters outside the basic Unicode range as two. Avoid `!` and `%` in the
  installation, profile and log paths. Keep the complete package and `user` together.
- **WebView2 is missing.** Install the **Evergreen Standalone Installer (x64)** from
  [Microsoft](https://developer.microsoft.com/microsoft-edge/webview2/#download-section)
  and reopen Desktop. For a private fixed runtime without administrator access,
  see “Open Desktop and fix startup problems” in the Full or Desktop guide
  `docs\DASHBOARD.md` ([setup online](https://github.com/adamczhang/Brilliance/blob/main/win/DASHBOARD.md#open-desktop-and-fix-startup-problems)).
- **Engine disconnected.** Standalone Desktop needs a separate local Full or Server
  installation. In **Settings → Local Brilliance engine**, select the trusted folder
  containing `Brilliance Server.cmd` even if it has a `current` subfolder.
  Choose **Select installation**, quit completely and reopen Desktop. In Full,
  **Clear selection** and restart to return to the built-in engine.

### A profile is missing or looks different

Run `& ".\Brilliance Server.cmd" -ListProfiles` in the installation you
intend to use. If a search returns nothing, try just the model family.
Earlier names still work. [Inspect the profile offline](SERVER.md#find-a-profile-offline)
with `-ProfileInfo` and check the YAML path. A copy in `user\profiles\`
can override the bundled profile. Pass the exact YAML path to select a
specific file. To check a saved default, run `-Setup -Show`.

In Desktop, open the local file under **Installed**. **Expert offloading**
and **Dynamic expert caching** offer only compatible presets. A locked
choice means there is no compatible alternative in this view.
Check the selected installation and preset before changing files.

### A model will not load

After unpacking, allow Windows Security a few minutes to check the files. A
background log can stay quiet during the [first start](#first-start-after-unpacking).
A background process ID confirms launch only. Wait for `server: listening` or
**Ready**. Save the [startup log](#find-the-files) before repeating the launch.

In Desktop, open **Last unsuccessful load** or **Server details → Startup log**.
If a switch stopped the previous model, choose **Review previous setup** when
offered, check the selection and choose **Load** to restart it.

| First error | What to try |
|---|---|
| Model, template, drafter or sidecar missing | Check the file path, revision and gated repository access. In Desktop choose **Review missing files…**. Repeat the original `-Fetch` with the same model directory to resume. For an existing file, give its full path with `-Model`. Add `-Fetch` to fetch declared companions. |
| Repository has several containers | Select a specific file. An interrupted fetch can use a complete existing copy. Otherwise the load stops. See [model files](SUPPORT.md#find-your-model-file). |
| Missing plugin or unsupported model | Check the provider, patch and [model requirements](SUPPORT.md#at-a-glance). For missing package files, [verify the installation](#check-repair-or-roll-back). |
| No usable card | Check [GPU support](SUPPORT.md#windows-and-gpu-requirements) and the decimal PCI bus in Device Manager. For MiniCPM5-2B on CPU, use `-Cpu` without card switches. This disables drafting. CPU fallback requires explicit selection. |
| Port already in use | Choose a free **Engine port** under **Advanced** or pass `-Port 8001` to the server launcher. Update the client to match. |

### Memory and context limits

Read the refusal before changing a profile. Desktop records estimate errors in
`plan.stderr.log` and `launcher.log` in the estimate folder.

- **Host admission refused.** Free system RAM or choose a smaller profile. Keep
  at least 6 GiB available. Even a message listing GPU users can refer to host
  RAM because displaced experts need somewhere to go.
- **Pinned pool too large.** If the model offers [streaming](SUPPORT.md#optional-expert-streaming),
  try **Stream from RAM**. It still needs pinned buffers and ordinary RAM.
  A smaller pinned pool can mean slower replies if experts fall back to the file.
- **Slow replies despite zero drive use at startup.** Check the
  [per-rank counters and shutdown logs](SUPPORT.md#how-to-read-the-evidence). Dynamic placement
  can evict an expert that a later request needs. Compare fixed placement
  where available. A missing counter means activity is unknown.
- **VRAM refused.** Check [other programs using VRAM](#other-programs-using-vram)
  on the affected card. With a local multi-card model, use `-Advise` to compare
  a single process with one process per card. Keep the memory guards enabled
  and leave `p2p:` at `auto` or the profile's `off` setting.
- **Serving less than requested.** Some one-card starts reduce concurrency,
  shorten context or read experts from disk. Set client limits from the ready
  message or **Server details**. See [memory budgets](SUPPORT.md#windows-memory-budget)
  and [context and concurrency](SUPPORT.md#context-slots-and-the-kv-cache).

### Client connection errors

1. On the server PC, [check a request](SERVER.md#check-a-request) at the printed
   address and port. A successful `/health` probe confirms the listener. Use
   `/v1/models` for the exact model ID and send a small request to check inference.
2. Check the [client base URL](SERVER.md#connect-a-client). A Messages client
   that appends `/v1/messages` can get a 404 from `/v1/v1/messages`. In a
   container or on another PC, `127.0.0.1` refers to that environment.
   Review [network access](SERVER.md#serve-a-private-network) before changing the listener.
3. For a 401, check the key available to the client. Before loading in Desktop,
   choose **Advanced → Enable local API**. Check the key reference and copy the URL
   and model ID from **Server details → Local OpenAI-compatible API**. Supply the
   actual key to the client securely. Desktop's private chat key is automatic.
   For chat alone, clear **Enable local API** if the reference is invalid.

### Unexpected results

| Symptom | What to check |
|---|---|
| Different replies at temperature zero | Compare one request at a time with the same cache state and `-Draft off`. To keep drafting on Qwen4, try `qwen4-35b-1card-df2-fixed`. See [issues 5 and 8](#evidence-notes-for-numbered-issues). |
| Slow generation | Leave CPU capacity free for the server. Check expert placement and compare like workloads in the [performance guide](PERFORMANCE.md). |
| Qwen-Image edits show colour noise | Try a different seed and check the research-only licence. |
| Video output fails | The default tries AMD's `h264_amf` first and may select an integrated GPU. Try the tested Windows Media Foundation encoder `h264_mf`. |
| Speech output returns 501 | Speech synthesis and music generation are unavailable. Qwen3-ASR handles transcription. |
| Missing hardware readings | Fleet needs AMD ADL for load and power. Windows may expose only the card's own PCIe link speed. A bridge can show `?`. |

### Stalls and crashes

**After a driver reset or HIP error 719 (unspecified launch failure), stop GPU
work, save your work and reboot before using the cards again.**

If a request or shutdown stops progressing, keep the log and capture the
thread stacks **while the server is still running**. Both Full and Server
include the capture tool. A stalled server can still return `ok` from `/health`.

Open PowerShell in the extracted engine folder, or in `current` after an
update. For a Windows service, use an elevated PowerShell window.

```powershell
Get-Process -Name radiance | Select-Object Id, StartTime, Path
```

Match the path and start time to your server. Check the process ID (PID)
against the one printed by `-Background` or [reported by the service](SERVER.md#diagnose-a-stall-or-failure).
Replace `1234` below with that PID. With one process per card, repeat for
each affected rank using the PIDs in the startup log.

```powershell
$serverId = 1234
$raw = Join-Path $env:TEMP "stacks-$serverId-$(Get-Date -Format yyyyMMdd-HHmmss).txt"
.\bin\brl-stacks.exe $serverId | Out-File -Encoding utf8 -FilePath $raw
Get-Content -Encoding utf8 -LiteralPath $raw
```

The tool briefly pauses each accessible thread in turn and leaves the
process running. Check the PID and thread count on the last line. A missing
thread stack or a `cannot open` error means the capture is incomplete.
Review the text for private paths and thread names before sharing it.

Only **Full** includes the symbol resolver. See **Tools** in Full's `README.txt`
and use the map from the same build of `bin\radiance.exe`. Keep the raw capture
for Server and for the supervisor at `runtime\brt\radiance.exe`. Its code differs
from the mapped executable.

If you haven't already requested a stop, use Desktop's **Stop**, the
[service controls](SERVER.md#reload-or-stop) or a [graceful stop](SERVER.md#stop).
For a background server, use the original server PID. On four-card Flash-Next,
let a long prefill finish before stopping while a large build runs.
Never force a GPU process to exit.
If shutdown stays stuck, save your work and restart Windows.

Flash-Next retries lost host writes. Exit status 70 means a block could not
be recovered. Keep the final `radiance: fatal:` line and the rank logs.
See [issue 1](#evidence-notes-for-numbered-issues) and the
[Windows service guide](SERVER.md#diagnose-a-stall-or-failure) for service failures.

## Diagnostics and support reports

Full and Server can prepare a report locally. With standalone Desktop, use the
selected engine's installation for the commands below. `-Prepare` leaves your
originals unchanged and sends nothing. Private upload is unavailable in this release.

### Find the files

Start with the log from the failed run. Keep the startup lines and the first
error, even if the final message looks more serious. Add a profile or benchmark
result if it helps explain what happened.

| Input | Where to look | Limit |
|---|---|---|
| `-Log` | For `-Background`, use the path printed at startup or supplied with `-Log`. The default is `radiance-<profile>.log` in the configured log directory or launch folder. For a foreground run, save the console output. | `.log` or `.txt`, 15 MiB |
| `-Profile` | Use the YAML after `--config` in the startup log or in the launcher's `radiance reads` line. A copy in `user\profiles` takes precedence over a packaged profile of the same name. | `.yaml` or `.yml`, 256 KiB |
| `-BetterBench` | In Desktop, look under `user\dashboard\benchmarks\<run>\`. For the CLI, use the run's output path or the file you chose with `--out`. Name a copy `results.json` if necessary. | Schema 2 `results.json`, 4 MiB |

In Desktop, check `user\dashboard\<run>\launcher.log` for startup problems and
`server.log` beside it for engine errors. With one process per card, check the
`.rank<n>.log` files beside the main log for the first error on a particular card.

For a failed BetterBench run in Full, look for `betterbench.log` in the run
folder. The `engine\` subfolder holds the launcher and server logs.

Supply at least one of `-Log`, `-Profile` or `-BetterBench`.
Use **one UTF-8 file of each relevant type**. A single log is enough. For the
examples, copy your inputs to an ordinary local folder such as `C:\Reports\case1`.
The helper rejects network drives, links, junctions and cloud placeholders anywhere
in input or output paths. This includes the updater's `current` junction. You can
run the helper from `current` while keeping the report files elsewhere.

### Check the current settings

For a startup problem, repeat your selection and overrides with `-Check` from
the installation root. Substitute your profile, decimal PCI bus and any local model
paths. Leave off `-Fetch`. This example saves a UTF-8 transcript in an existing folder.

```powershell
& ".\Brilliance Server.cmd" qwen4-35b-1card-df2 -Bus 3 -Check *>&1 |
    Out-File -FilePath C:\Reports\case1\serve-check.txt -Encoding utf8
```

The check shows how the launcher resolves the configuration now. It starts no
server. Pass the transcript as `-Log` if useful. Keep the original startup log
for the exact settings and card assignments at the time of the failure.

### Prepare and attach on GitHub

GitHub issues and attachments are public. [Review every file](#privacy-review) before sharing.

Open PowerShell in the active package folder, either the extracted folder or
`current` after an update. Use the bundled [management commands](SERVER.md#management-commands).
Replace the example filenames and issue number with yours. Omit `-Issue` for a
new issue. The number only labels the report.

```powershell
$case = 'C:\Reports\case1'
.\runtime\python\python.exe -I -B engine\manage.py support -Prepare -Issue 14 `
    -Log "$case\server.log" -Profile "$case\qwen4-35b-1card-df2.yaml" `
    -OutputDirectory "$case\review" -Zip
```

For a BetterBench report, you can prepare just the result.

```powershell
.\runtime\python\python.exe -I -B engine\manage.py support -Prepare `
    -BetterBench C:\Reports\case1\results.json -OutputDirectory C:\Reports\case1\bench-review
```

Choose a fresh output folder, separate from the inputs. `-Force` can replace
a previous report after a warning. From a source checkout, run `.\win\serve.cmd`
for the check and `python -I -B win\engine\manage.py support` with the same
report options from the repository root.

1. [Review the contents](#privacy-review) of the output folder, including
   `manifest.json`. Check the machine summary, launch settings, filenames,
   file sizes, SHA-256 hashes and redaction counts. Missing details appear as
   `unknown`. The hardware summary describes the PC preparing the report.
2. To remove a file or private text, edit a separate input copy and prepare a
   new report. This keeps the files, manifest and optional ZIP consistent.
3. Open the [Brilliance bug form](https://github.com/adamczhang/Brilliance/issues/new?template=bug_report.yml)
   or add a comment to an existing issue. Give the steps to reproduce the failure, the
   version and commit from the active `MANIFEST.json`, driver version, GPU
   models and PCI buses, model file, profile changes and a redacted launch command.
   Include relevant overrides such as `-Bus`, `-Model`, `-Draft`, `-Sidecar`
   and `-Env` after removing private values.
4. Attach the reviewed copies and `manifest.json`, or the reviewed
   `support-report.zip` containing them. Keep `report.json` local if present.
   The helper omits a ZIP of 25 MB or larger. Attach files individually in that
   case. For `.yml`, use the ZIP or prepare from a `.yaml` copy.

If you can share only an excerpt, paste the reviewed error in a code block
with the model, settings and steps to reproduce it.

### Privacy review

The filter masks recognized authorization headers, credentials, private settings,
IP addresses and usernames in Windows home paths. By default it also hides the
last-user excerpt in Brilliance DEBUG request lines and the HTTP response body
in BetterBench error fields. The HTTP status remains visible. `-KeepPromptText`
preserves those excerpts and records the choice in `manifest.json`.

Read every attachment, even with the defaults. Other prompt text, filenames,
model and profile names, path segments, free-form notes, exceptions and custom
fields can identify you or contain secrets. Check the ZIP contents before
sharing it. If an agent prepares the report, have it show you the exact files and wait
for your approval before sharing.

## Updates and recovery

| Starting point | What to do |
|---|---|
| Full or Server | [Update the complete edition](#update-full-or-server) or [verify, repair or roll back](#check-repair-or-roll-back). If Python fails, [use independent recovery](#recover-without-bundled-python). |
| Standalone Desktop | It ships without an engine, updater or bundled BetterBench. Update the selected Full or Server installation in its own folder. For a new standalone app, extract it separately and [reconnect the engine](#desktop-will-not-open-or-connect). |
| Registered Windows service | Follow [moving a service to a new release](SERVER.md#moving-a-service-to-a-new-release). The service uses the registered executable. Skip the portable upgrade. |
| Brilliance 2 portable from 2026.12.27 | [Upgrade directly to stable Full](#move-from-the-december-27-portable-release) or [install separately](#install-in-a-fresh-folder-or-change-editions) to keep all rollback history. |
| Older release or changing editions | [Install in a fresh folder](#install-in-a-fresh-folder-or-change-editions). |
| Scoop | Run `scoop update brilliance`. The built-in updater refuses a Scoop installation. |

### Back up your data

Before changing files, save any µPi replies you need. Chat lives in memory.
Quit Desktop completely, including the notification-area icon, and stop the
installation's servers and services. Copy the entire `user` folder to a private
backup. If Desktop uses another installation, back up both copies of `user`.
Keep separate backups of external models, templates, sidecars, custom profiles,
working folders and older versions you need.

Include `settings.json`, `profiles` and any downloaded models in `user`. For
preferences, saved load settings and BetterBench results, see “Back up your
Dashboard data” in `docs\DASHBOARD.md` (Full or Desktop) ([online checklist](https://github.com/adamczhang/Brilliance/blob/main/win/DASHBOARD.md#back-up-your-dashboard-data)).

Updates and rollbacks share `user`. Rolling back the program leaves that data
in its current state. Restore a backup separately first and check paths and
settings. Keep originals and any `.bak` or `.corrupt.bak` copies until you
have checked the result. Backups can contain private paths and old chat history.

### Update Full or Server

1. [Stop the installation and back up your data](#back-up-your-data).
2. Double-click `Updater.exe` in the folder you want to update. Each updater
   maintains its own installation, even if Desktop uses another engine.
3. Review the offer. Type `UPDATE ALL` to install or press Enter to cancel.
   If interrupted, run the updater again. Reopen Desktop after it finishes.

Full updates Desktop, its tools and Server together, including KTQ.
Server stays Server. Updates, repairs and rollbacks keep the installed edition
and skip the legacy bootstrap. Individual component updates are disabled.

For an optional release notice, run `.\Updater.exe -Notice` from the installation
root. It checks at most once a day. Launching a model skips the check. Desktop
has no background release checks or update controls. For announcements, choose
**Watch → Custom → Releases** on the [repository](https://github.com/adamczhang/Brilliance).

### Check, repair or roll back

Open PowerShell in the Full or Server installation root. If an older root
launcher lacks an option after an upgrade, use the active package's
`.\current\Updater.exe` with the same option. Run each command separately.
[Stop and back up](#back-up-your-data) before any change.

| Task | Command |
|---|---|
| Preview the offer without downloading a package | `.\Updater.exe -WhatIf` |
| Inspect the active version, channel, components, processes and rollback target offline | `.\Updater.exe -Inspect` |
| Check for missing or changed files against the local manifest | `.\Updater.exe -Verify` |
| Restore managed files from the exact installed release | `.\Updater.exe -Repair` |
| Install the complete update **without a prompt** | `.\Updater.exe -Update` |
| Return to the previous complete version **without a prompt** | `.\Updater.exe -Rollback` |

The server launcher accepts `& ".\Brilliance Server.cmd" -Update -WhatIf`
to preview on the current channel (stable by default), `& ".\Brilliance Server.cmd" -Update`
to install and `& ".\Brilliance Server.cmd" -Update -Rollback` to go back.
Repeat rollback to switch forward. Keep channel switches separate from rollback.
For channel selection, see “manage.py update” in
`docs\REFERENCE.md` ([command reference online](https://github.com/adamczhang/Brilliance/blob/main/REFERENCE.md#managepy-update)).

Repair keeps the installed version. It saves changed managed files, including
edited built-in profiles, under `user\repair-backup` and leaves extra files alone.
Use `user\profiles` for custom profiles. Verification checks local consistency only.

### Recover without bundled Python

If Python is missing, damaged or fails partway through startup, use the
independent PowerShell updater in the active package. `-Recovery` skips Python
and requires `libexec\brilliance\update.ps1`. From the installation root,
check first, then repair if needed.

```powershell
.\Updater.exe -Recovery -Verify
.\Updater.exe -Recovery -Repair
```

If only the recovery script is missing and Python still works, use ordinary
`-Repair`. Repair needs the exact release ZIP and matching checksum. If either
is unavailable, the manifest or updater is damaged, or neither route runs,
[install a fresh official ZIP](#install-in-a-fresh-folder-or-change-editions)
and keep the original installation intact.

### Find the active version after an update

The updater checks the ZIP checksum and verifies the extracted files against
`MANIFEST.json` before switching `current` to `versions\<version>`. It keeps
the active and previous versions. Keep models outside `versions`.

- Continue using `Brilliance Server.cmd` and, in Full, `Brilliance Desktop.exe`
  in the installation root. These follow the active version. Existing PowerShell
  scripts can use `serve.ps1`.
- Run direct Python commands from `current` and read the active guides in
  `current\docs`. The root folders `bin`, `tools`, `libexec`, `share` and
  `docs` link into the active package.

### Move from the December 27 portable release

The original 2026.12.27 `-win64.zip` contained the whole product. On releases
with Full and Server, the plain `-win64.zip` is a temporary bootstrap for the
old updater. **Never install that bootstrap manually.**

**Activating the bootstrap removes all rollback history older than the current
version, even if you decline Full.** Serving pauses during the handoff. Use a
[fresh folder](#install-in-a-fresh-folder-or-change-editions) if you want to
keep all history, switch to Server or proceed without the legacy Goose files.

1. [Stop servers and back up your data](#back-up-your-data), including older
   versions. Leave the Goose files in place for the old updater.
2. Reopen the old Desktop and accept its update, or run `.\serve.ps1 -Update`
   in the old installation. The old updater fetches the bootstrap automatically.
3. Reopen Desktop from that folder. At **Brilliance upgrade**, choose **Yes**
   to install the latest stable Full, skipping intervening releases, or **No**
   to restore the original installation. At the bootstrap you can instead run
   **one** of the following commands.

```powershell
.\serve.ps1 -Update -UpgradeFull   # Install the latest stable Full
.\serve.ps1 -Update -Rollback      # Restore the original installation
```

Check your models, settings and profiles. Keep the old folder for Goose
history. µPi cannot import those conversations.

### Install in a fresh folder or change editions

1. [Stop and back up](#back-up-your-data). Download the official
   [release](https://github.com/adamczhang/Brilliance/releases) ending in
   `-win64-full.zip` or `-win64-server.zip` and the matching `.zip.sha256`.
2. In PowerShell, substitute the actual ZIP path in
   `Get-FileHash -Algorithm SHA256 -LiteralPath 'C:\Downloads\Brilliance.zip'`.
   Compare the hash with the checksum file. Stop if they differ.
3. Extract the entire ZIP into a new, empty, short, writable folder. Leave old
   binaries, `current`, `versions` and the original `user` tree in place.
   Reapply compatible settings selectively. Copy custom profiles into
   `user\profiles` under unused names.
4. Select existing models, including any in the original `user\models`.
   Check templates and sidecars, load a model and [test a request](SERVER.md#check-a-request)
   before moving files or retiring the old installation. The new installation
   has its own rollback history.

## Known issues

For a failure after sustained Qwen4 image and text use on an RX 9070 XT,
share only existing, redacted diagnostics on [#38](https://github.com/adamczhang/Brilliance/issues/38).
For another fatal two-card checkpoint restore, reopen
[#37](https://github.com/adamczhang/Brilliance/issues/37) with the full server log
after reviewing it for sensitive data. The original report followed a long Qwen4
conversation on 2026.12.13. A repeat at the reporter's settings passed 720K tokens
without reproducing the fault. The issue closed and startup and copy logs now give
more detail.

Save important µPi replies before quitting Desktop. Conversations live in memory.
Keep the original Goose folder for old history. Desktop does not import it.
Automation covered the tray menu, reopening the same process and Quit. A physical
click on the Explorer tray icon remains untested. See Full's `DASHBOARD.md`.

**Open** covers defects and pending verification. **Preview** marks working features
with limited qualification. **Not supported** marks a current boundary.
**Explained** covers measured behavior and numerical tolerances.
[Numbered notes](#evidence-notes-for-numbered-issues) give reproduction conditions and workarounds.

| Issue or limit | Owner | Evidence | Status | Next check |
|---|---|---|---|---|
| 1. Flash-Next host-memory writes can be lost. Keep resend enabled. | GPU collectives | [Issue 1 notes](#evidence-notes-for-numbered-issues) | open | Trace the origin of a lost write and verify resend and bounded failure on the exact wire and wht6. |
| 2. HIP virtual memory is on by default with exactly one visible device and off with more. Multi-card fleets need explicit per-model GPU budgets. | Windows HIP and fleet | [Issue 2 notes](#evidence-notes-for-numbered-issues) | open | Check the next HIP runtime for sparse commits, budget enforcement and repeated fleet switching with several visible devices. |
| 3. Windows caps pinned memory by visible device count. DeepSeek TP2 also requires at least 6 GiB of available host memory at its projected peak. | Windows memory placement | [Issue 3 notes](#evidence-notes-for-numbered-issues), [DeepSeek profile settings](SUPPORT.md#deepseek-v41-flash-1214-iqr-v4-u2fast) | open | Verify preallocation refusals at both guards and the layout chosen within them. |
| 4. The GPU package requires explicit `-Cpu` to serve without a usable card. MiniCPM5-2B IQ8R passed a CPU first-run request with drafting off. | Windows launcher and packaging | [Issue 4 notes](#evidence-notes-for-numbered-issues), [Qualification evidence](SUPPORT.md#qualification-evidence) | preview | Check no-card refusal on a CPU-only Windows host, then repeat the local first run and exercise the text and tool APIs with `-Cpu`. |
| 5. At temperature zero, drafting can change wording relative to `-Draft off`. An adaptive window can also vary between runs. `BRILLIANCE_EXACT_VERIFY=1` matched short Hy4-flash M410 and Flash-Next probes only on covered paths. | Speculative decoding | [Issue 5 notes](#evidence-notes-for-numbered-issues) | open | Find the layers that still part on ERNIE, Qwen4, Qwen3.8-27B, Inkling, Ling EXL3 and Hy4 m300 with exact verify on, and compare long prompts. |
| 6. Dashboard load and power require AMD ADL. | Windows dashboard | [Issue 6 notes](#evidence-notes-for-numbered-issues), [Dashboard behavior](SUPPORT.md#upstream-features) | open | Check packaged browser display with ADL available and unavailable. |
| 7. Some archive and console tools cannot handle paths outside the active code page. | Windows packaging | [Issue 7 notes](#evidence-notes-for-numbered-issues) | open | Repeat unpack, configure and serve from a Unicode path with the documented ZIP tool. |
| Windows Security can delay the first start after unpacking by two to three minutes. Wait for the check to finish. | Windows packaging | [First-start timing](#first-start-after-unpacking), [Known limits](#a-model-will-not-load) | explained | Check whether signing the plugin DLLs, or a smaller set of new DLLs, shortens the first start. |
| 8. Flash-Next output can vary with shared steps and prefix-cache state. | Model numerics | [Issue 8 notes](#evidence-notes-for-numbered-issues) | open | Retain fixed batch and cache comparisons and replay a client workflow with background requests. |
| 9. Fleet startup warm-up can leave both members of an exclusive group resident. | Fleet scheduler | [Issue 9 notes](#evidence-notes-for-numbered-issues) | open | Reproduce request admission during a partner's warm-up and verify single residency if the scheduler changes. |
| 10. The MiniCPM5-2B IQ8R DSpark drafter is unavailable on CPU kernels. | CPU kernels | [Issue 10 notes](#evidence-notes-for-numbered-issues), [Qualification evidence](SUPPORT.md#qualification-evidence) | not supported | Verify the missing int8 norm and a CPU launch with drafting enabled once the kernel is implemented. |
| 11. Saturating the host's logical processors can sharply slow decoding. | Runtime performance | [Issue 11 notes](#evidence-notes-for-numbered-issues) | open | Repeat a controlled decode comparison with and without CPU headroom after scheduler changes. |
| 12. Flash-Next TP4 stops are bounded without CPU load beside them when idle, mid-decode, and mid-prefill, both when the request finishes inside the drain and when the drain runs out and ends it. A stop while a large build runs beside the server is untested. | Windows shutdown and HIP | [Observed hard lock and the four-card stop checks](#evidence-notes-for-numbered-issues), [the stop contract](SUPPORT.md#stopping-a-multi-card-server) and its stop journal | preview | Repeat the mid-prefill stops, including one whose drain runs out, with a large build running beside the server and the stop journal on. Until then, don't stop a four-card server mid-prefill while a large build runs. |
| 13. Some Qwen-Image 2.1 edits produce colour noise. | Image pipeline | [Issue 13 notes](#evidence-notes-for-numbered-issues) | open | Compare the affected seeds, sizes and prompts with the same container upstream on Linux and retain a regression fixture. |
| 14. Historical DeepSeek-V4.1-Flash-1017 result only. TP2 matched TP4 in distribution within a measured numeric tolerance (median KL 0.017 at confident positions). Greedy text can differ token by token across layouts. This comparison does not establish parity for 1214. | DeepSeek graph and collectives | [Issue 14 notes](#evidence-notes-for-numbered-issues) | explained | Keep the five-layer TP2/TP4 collective and routing regression fixture in the host test suite. |
| Flash-Next long-run stability is unproven on the current profiles. No multi-hour soak covers the current TP2 or TP4 settings. | Windows runtime qualification | [Flash-Next profile coverage and earlier TP4 soak](SUPPORT.md#models-and-card-counts) | open | Run multi-hour checks for the current settings before claiming long-run stability. |
| In 0.3.2, four-card Flash-Next prefill of long prompts was slower than in 0.3.1. On `flashnext-4card`, about 5% at 8K tokens and 9-11% at 16K-128K. A Radiance 2.3 change sent the weighted four-card reductions of the pipelined prefill over the plain 16-bit host wire instead of the coded one. Fixed in 0.3.3. They take the coded wire again, with identical output, and four-card prefill is back at 0.3.1's level (about 5,900 tok/s at 16K and 6,050 at 32K). Decode, prompts up to 2K tokens and two-card prefill were not affected. | Runtime performance | [Model and card coverage](SUPPORT.md#models-and-card-counts) | explained | Fixed in 0.3.3. The release's four-card speed check measures prefill against 0.3.1's. |
| Desktop apps can use more than the roughly 445 MiB per GPU left by `flashnext-4card`. Check the startup log for competing programs. | Windows memory placement | [GPU reservations](#other-programs-using-vram), [Other programs on a serving card](#memory-and-context-limits) | open | Verify the report and refusal with a small model and one desktop app holding VRAM on one card. |
| In 0.3.0, `ngram-placement: auto` on one card could pin Flash-Next's 47.7 GiB n-gram table on top of its expert pool, leaving about 4 GiB of host memory spare. When other processes then took memory, the next GPU call could hang instead of failing (issue 3). Now `auto` keeps at least 6 GiB free beside a RAM copy and checks again just before pinning, reads a table larger than a quarter of RAM from the file (prefetched) on Windows, and the backend refuses any pin larger than the RAM available at that moment. The one-card Flash-Next profiles keep `ngram-placement: disk`. | Windows n-gram placement | [Issue 3 notes](#evidence-notes-for-numbered-issues) | explained | In a one-card check, auto chose the file, and 55.9 GiB stayed available while serving |
| Changlang1's u21 ERNIE-5.5 container does not start on four cards in one process. Twice on the test machine (2026-12-12, four cards, the bus-32 layout), after every rank had loaded its weights, the third rank's startup thread waited inside the HIP runtime while creating a stream (`hipStreamCreateWithFlags`) and never returned, and Ctrl-Break did not stop the process. No four-card u21 profile ships. `ernie55-u21-2card` is the supported layout. The other four-card ERNIE profiles are unaffected (`ernie55-4card-iq3rs-ppc-dspark` passed the same day). | ERNIE-5.5 four-card startup | [u21 notes](SUPPORT.md#ernie-55-flash-preview-changlang1s-u21) | open | Repeat the start with the HIP runtime log on, and try the u21 container one process a card |
| Windows service runs as LocalSystem and is a preview. | Windows service lifecycle | [Preview verification and gaps](SERVER.md#qualification-in-an-elevated-powershell) | preview | Verify elevated SCM install, key ACLs, readiness, stop and detachment, boot and preshutdown, reinstall and one-restart recovery. |
| Distribution basis for the complete AMD Windows HIP runtime DLL remains unresolved. | Windows runtime packaging | “AMD's Windows HIP distribution terms” in `share\doc\radiance\third_party\THIRD-PARTY.md` ([runtime inventory and terms online](https://github.com/adamczhang/Brilliance/blob/main/win/licenses/THIRD-PARTY.md#amds-windows-hip-distribution-terms)), [AMD's Windows build record](https://github.com/ROCm/TheRock/blob/9a27442c51d1857d642a0990bdd5de19a55226aa/docs/development/windows_support.md#building-clr-from-partial-sources) | open | Document terms covering the exact binary and its linked archives, or qualify a runtime with documented distribution terms. |
| The Sandbox fleet is preview. Switching to LTX on one card produced a VRAM-admission 503. LTX worked when loaded first in a fresh Sandbox. | Fleet scheduler and dashboard | [Qualification evidence](SUPPORT.md#qualification-evidence), [Sandbox profile](SERVER.md#sandbox-and-fleet) | preview | Repeat the one-card sequence with VRAM readings before LTX admission. Exercise the browser workflows, multi-card entries and reload from the package. |
| Cancelling an active MiniCPM5-2B IQ8R decode on one card is unverified. The local first run and tested text and tool APIs are qualified. | Model qualification | [Qualification evidence](SUPPORT.md#qualification-evidence) | open | Disconnect a streaming client while generation is still active, confirm the engine records an abort and verify that the next request succeeds. |
| LTX-2.5 videos are at most 161 frames (6.7 s) on Windows, as in 0.3.0. Upstream Radiance now allows 321 (13.4 s), but the activation arena is sized from that ceiling, and at 321 frames it does not fit beside LTX-2.5 on one 32 GB card, so the Windows build keeps the lower ceiling and `ltx-2.5-1card` starts as before. | Video generation | [Video generation](SUPPORT.md#upstream-features) | explained | Raise it when the arena is sized per request, or for a card with more memory. |
| AMD AMF encoding, encoder fallback and refusal with neither encoder available are unverified for LTX-2.5. Standalone one-card jobs are qualified with Windows Media Foundation H.264. | Video pipeline and packaging | [Qualification evidence](SUPPORT.md#qualification-evidence), [Video feature checks](SUPPORT.md#upstream-features) | open | Run the one-card jobs with `h264_amf` selected, then verify the default fallback to `h264_mf` and clean refusal when both encoders are unavailable. |
| The recommended DeepSeek-V4.1-Flash-1214 V2 TP4 profile serves one 32K session. It verifies three DSpark drafts for greedy requests and one to five with sampling. The optional V2 equal and uneven TP4 profiles allow up to 16 active requests. The older TP2 profile keeps drafting off. | DeepSeek model qualification | [DeepSeek profile settings](SUPPORT.md#deepseek-v41-flash-1214-iqr-v4-u2fast) | preview | Verify same-container parity, cancellation, stop, admission and queue behavior at each profile's request limit. |
| DeepSeek TP2 dry planning has a separate verification gap. | Windows launcher and DeepSeek placement | [DeepSeek memory placement contract (online only)](https://github.com/adamczhang/Brilliance/blob/main/arch/deepseek41/CONTRACT.md) | open | Check that `--plan-only` prints the complete plan and guard verdict or gives a specific refusal without loading the model. |
| Flash-Next's lossy `tp-wire: wht6` (set by hand, no shipped profile uses it) and the opt-in two-card pipelining apply to eligible prefill steps only. | GPU collectives and model qualification | [Wire and pipeline checks](SUPPORT.md#models-and-card-counts) | preview | Repeat the parity and fault-recovery probes on eligible steps and qualify a full serving profile. |
| Flash-Next layouts at TP3 and TP8 have no Windows run evidence. (One card, `flashnext-1card`, is a preview since 0.3.2.) | Tensor parallel qualification | [Model and card coverage](SUPPORT.md#models-and-card-counts), [Tensor parallel coverage](SUPPORT.md#upstream-features) | open | Check admission within the applicable pin and VRAM budgets, then verify serving and stopping at each claimed card count. |
| Flash-Next on one card does not speed up with more requests. It reached about 56 tok/s in all with one request or four, with about 42 GiB of experts read over PCIe from the host pool at every step. Prefill is slow for the same reason, and the 1 GiB prefix cache holds about 75K tokens, less than one full 200K conversation. It needs about 80 GiB of free host memory. | Model qualification | [Model and card coverage](SUPPORT.md#models-and-card-counts) | preview | Soak, a stop under load and concurrency qualification. Use two or four cards where available. |
| Context and concurrency limits share a single KV budget. Flash-Next TP2 has room for about one full-length context. | KV cache and admission | [Context and slot measurements](SUPPORT.md#context-slots-and-the-kv-cache) | open | Verify startup cache totals, one maximum-length request and admission under mixed prompt lengths. |
| The GPU package targets gfx1201 and gfx1200 only. | Windows build and HIP | [Windows GPU coverage](SUPPORT.md#windows-and-gpu-requirements) | not supported | Qualify a package built for any additional advertised GPU target, including device kernels and model serving. |
| The packaged workflow requires Windows 11. | Windows packaging and qualification | [Runtime requirements](SUPPORT.md#windows-and-gpu-requirements) | not supported | Verify install, launch and shutdown on any additional Windows version before listing it. |
| The maintainers have not run a Radeon RX 9070 or driver versions beyond the tested Adrenalin version. One RX 9070 XT passed the validation kit with 2026.12.20 ([#51](https://github.com/adamczhang/Brilliance/issues/51)). | Windows hardware qualification | [Tested hardware and driver](SUPPORT.md#windows-and-gpu-requirements) | open | Repeat first run and stop on an RX 9070 with a model that fits and on each newly claimed driver. |
| Peer-to-peer and the upstream P2P-only two-card collectives are unavailable on Windows. | Windows HIP and collectives | [Transport and collective support](SUPPORT.md#upstream-features) | not supported | Validate peer-access capability, direct transfers and collective parity before enabling those paths. |
| Linux AQL launch optimizations are unavailable on the native HIP backend. | Windows HIP | [Backend capability comparison](SUPPORT.md#upstream-features) | not supported | Verify equivalent native HIP paths and compare output and decode performance before claiming parity. |
| Automatic process exit on a stall (`scheduler.stuck-exit`) is unavailable on Windows. Stall status depends on a blocked host wait. | Windows stall watch and lifecycle | [Hang detection behavior](SUPPORT.md#upstream-features) | not supported | Verify real-hang detection and bounded shutdown or recovery before enabling automatic exit. |
| Shared n-gram RAM placement has device tests. Windows disk placement uses mapped reads, and warming skips when headroom is low. | Windows n-gram placement | [Placement, headroom and warm measurements](SUPPORT.md#upstream-features) | open | Check a shared-table run end to end and verify skip behavior and output parity across warm and cold starts. |
| Speech synthesis and music generation are unavailable. | Windows audio generation | [Endpoint refusals](SUPPORT.md#upstream-features) | not supported | Qualify the audio route and its streaming behavior with supported speech and music models. |
| JPEG XL input is unavailable in the bundled FFmpeg build. H.264 decoding carries no patent licence from the package. | Media packaging | [Input coverage](SUPPORT.md#upstream-features), “H.264” in `share\doc\radiance\third_party\THIRD-PARTY.md` ([component record online](https://github.com/adamczhang/Brilliance/blob/main/win/licenses/THIRD-PARTY.md#h264)) | not supported | Qualify a JPEG XL-enabled build before advertising it and verify that package notices match the H.264 components. |
| Image generation returns base64 rather than URLs. SDXL edits are unavailable. | Image API | [Image format and endpoint checks](SUPPORT.md#upstream-features) | not supported | Exercise URL responses or SDXL editing end to end before advertising either feature. |
| Media inputs and APIs depend on the loaded model. Gemma 4 31B and Qwen3.6-35B refuse audio. | Model capability checks | [Per-model coverage](SUPPORT.md#models-and-card-counts), [Endpoint behavior](SUPPORT.md#upstream-features) | not supported | Verify the declared input modalities, successful requests and clean refusals for each profile offering media. |
| Qwen3.6 can repeat a required tool call unless parallel calls are disabled. | Tool calling and model templates | [Qwen3.6 profile checks](SUPPORT.md#models-and-card-counts) | open | Retain required-tool regression coverage for both parallel calls and single-call requests. |
| Grammar and infill coverage is limited. Qwen3.8 chat refuses GBNF, regex is unavailable, and infill needs model tokens and can expose a separator. | Structured output and completion APIs | [Grammar and infill checks](SUPPORT.md#upstream-features) | open | Validate supported formats, chat-template refusal and fill-in-the-middle end markers on the claimed models. |
| EmbeddingGemma refuses inputs over 8,192 tokens. Nemotron rerank refuses pairs over 32,768 tokens. | Embeddings and rerank | [Endpoint limits](SUPPORT.md#upstream-features) | not supported | Verify boundary acceptance and over-limit refusal for each advertised model and input type. |
| Drafting options vary by model. Flash-Next, Inkling 2, Gemma 4 and Hy4-flash apply runtime control vectors. Flash-Next's and Inkling 2's were checked on Windows, and Gemma 4's steering is unchecked because no Gemma 4 vector ships. Hy4 serves static Project and Add. | Architecture plugins | [Drafting and control-vector checks](SUPPORT.md#upstream-features), [Hy4 profiles](SUPPORT.md#hy4-flash-exl3-v3-m300-and-m410) | preview | Qualify each advertised option on the supported profiles and exercise startup refusals on other models. |
| A separate drafter file (`draft-model:`) serves only a container `rad-drafter` wrote for that model, Mistral Medium 3.5's EAGLE head being the one shipped. Other drafters are merged into the model's container at conversion. A `draft-model:` file that is not there is refused at load in one line. The launcher warns first and asks whether to download it or serve without it. | Speculative decoding and configuration | [Drafting support](SUPPORT.md#drafting-steering-and-card-transfers), “Speculative decoding (drafting)” in `docs\REFERENCE.md` ([settings online](https://github.com/adamczhang/Brilliance/blob/main/REFERENCE.md#speculative-decoding-drafting)) | open | Exercise the load-time refusal of a missing drafter file on a card. |
| For Mistral Medium 3.5 pictures the `[IMG_BREAK]` token is read from the Q4_K text row instead of the mmproj's BF16 copy, and the tower's attention (head size 104) runs a scalar path that is slow on very large pictures. | Picture pipeline | [Models and card counts](SUPPORT.md#models-and-card-counts) | open | Read `[IMG_BREAK]` from the mmproj's copy and give head size 104 a device attention kernel. |
| Mistral Medium 3.5 on four cards decodes about 22 tok/s plain. Each token reads every weight, and the cards sit at their 240 W limit at -20% board power. mistral3 sums its 4-bit weights with fused multiply-adds by default, so its log-probabilities differ in the last bits from llama.cpp's and from builds before it (`RADIANCE_MISTRAL3_FMA=0` turns it off). The checked replies are unchanged. A reply cut by `max_tokens` in the middle of a character ends in U+FFFD (llama.cpp holds the partial character back), and tool-call arguments come back compactly re-serialized (equal once parsed). | Mistral 3 model and API | [Models and card counts](SUPPORT.md#models-and-card-counts) | open | Hold a partial UTF-8 character back at a length stop. |
| Runtime LoRA on rotated int8 and OpenBLAS-backed GPTQ conversion are unavailable. | Windows plugin and quantization builds | [LoRA and GPTQ build limits](SUPPORT.md#upstream-features) | not supported | Port and test the respective Windows builds, including adapter application and GPTQ parity. |
| Windows `rad-convert` is CPU-only and refuses `--gpus`. Export requires Python, with extra packages for LoRA folding. | Conversion and export tools | [Conversion and export coverage](SUPPORT.md#upstream-features) | not supported | Revalidate the packaged CPU conversion and export on a clean host. Qualify GPU conversion before making a GPU claim. |
| A repository ID with several containers is refused. Choose one file. Failed transfers stop loading unless a complete existing copy can be used. | Model fetch and launcher | [Repository fetch and fallback rules](#a-model-will-not-load) | open | Check cold fetch, interrupted resume, multi-container refusal, revision pinning and checksums for the DeepSeek 1214 model and template. |
| Legacy and incompatible containers need replacement or conversion. | Model loading and conversion | [Container and checkpoint compatibility](SUPPORT.md#find-your-model-file) | not supported | Exercise startup refusals and successful conversion or load for each newly advertised format. |
| Reload applies model changes. Changes to `server:` or `cards:` require a restart. | Fleet configuration | [Windows reload behavior](SERVER.md#reload-a-model) | not supported | Verify that model changes apply and that a rejected server or card change leaves the active configuration intact. |
| Plugin SDK requires a source build. Linux scripts and Docker tooling are outside the Windows package. | Windows packaging and SDK | [Package tooling coverage](SUPPORT.md#upstream-features) | not supported | Validate any newly shipped tools or SDK from a clean unpack before listing them as package features. |
| Sidecar LoRA, decision models and 3-D shape models have no Windows run evidence. Streaming KV has community evidence only (2026-12-08, [issue #14](https://github.com/adamczhang/Brilliance/issues/14#issuecomment-7506316132)) covers stock 0.4.0, `kv-resident` 32768 (raised to 65664), `kv-host-tokens` 1600000, i8 KV, a 351,029-token prompt served end to end with no errors (TTFT 54.47 s). | Windows model qualification | [Upstream feature coverage on Windows](SUPPORT.md#upstream-features) | open | Run end-to-end fixtures for each feature before claiming Windows support. |
| Other upstream models and unlisted profile layouts or modalities are unqualified. | Windows model qualification | [Model coverage](SUPPORT.md#models-and-card-counts), [Container coverage](SUPPORT.md#find-your-model-file) | open | Check the exact container, profile, card count and modalities before extending support. |
| Fresh ZIP checks and named client round trips cover a limited host and client set. | Windows first-run and client integration | [Client setup record](SERVER.md#connect-a-client), [Tested Windows configuration](SUPPORT.md#windows-and-gpu-requirements) | open | Repeat first run, browser rendering and tool round trips with the release ZIP on a clean Windows host. |
| Published throughput describes the measured model, profile and hardware settings. | Runtime performance | [One-card measurements](SERVER.md#measured-on-qwen38-27b), [Multi-card profile evidence](SUPPORT.md#models-and-card-counts) | open | Repeat the fixed protocol on the release package with matched inputs, tuning and card links before extending any performance claim. |
| Startup reports PCIe speeds at card links. Upstream bridge speeds can show `?`. | Windows hardware reporting | [PCIe reporting limit](#unexpected-results) | open | Check bridge readings against a known topology if Windows exposes that data. |
| Gated downloads and model usage or redistribution conditions depend on the individual model licence. | Model packaging and licence notices | [Model terms](TERMS-OF-USE.md#the-models-and-their-licences), `share\doc\radiance\model-licenses\index.md` ([licence records and access conditions online](https://github.com/adamczhang/Brilliance/blob/main/win/model-licenses/index.md)) | open | Check the upstream licence and the package's notices and terms for each shipped profile. |
| One process a card serves on up to 8 cards, needs one card in common among several models, and does not yet carry `p2p: on` or a generator's LoRA adapters. It refuses them by name at start. | Process per card | [One process a card](SUPPORT.md#one-process-a-card-process-per-card) | preview | Run the prefix cache's host tier on the cards, then repeat the identity and stop checks. |
| Windows reads pinned host memory in place more slowly than Linux, so a model whose experts sit in a pinned host pool loses decode and prefill speed. DeepSeek 1017 on two cards, one process a card without the prefill stager reached about 29.4 tok/s decode and 141 tok/s prefill at 2K, against about 38.7 and 420 on Linux. The cause is the pools' coherent memory type. With non-coherent pools the same profile reached about 35.7 and 413, with identical greedy text. That switch (`BRILLIANCE_PINNED_COHERENT=0`) is process-wide and not safe for pinned buffers the cards write. Since 0.4.0, `host-pool-noncoherent` (on by default) allocates only the expert pools non-coherent, on a static profile (`deterministic: true`) whose plan puts nothing on the drive tier or in the RAM store. Nothing writes those pools after the load. Every buffer a card writes stays coherent, and dynamic profiles (Flash-Next) are unchanged. The startup log's `host pool:` line says which way each rank went. The prefill stager (`prefill-stage: on`, as in `ernie55-4card-ppc`) copies the pooled experts to the card for prefill and avoids most of the prefill loss. | Windows memory placement | [One process a card](SUPPORT.md#one-process-a-card-process-per-card), [DeepSeek measurements](SUPPORT.md#models-and-card-counts), “Expert placement on Windows” in `docs\REFERENCE.md` ([settings online](https://github.com/adamczhang/Brilliance/blob/main/REFERENCE.md#expert-placement-on-windows)) | open | Measure the speed with `host-pool-noncoherent` on against off. 0.4.0 checked its output and stability. Speed was unmeasured. Greedy text identical on and off on `deepseek41-2card`, `ernie55-4card-ppc`, `glm53-flash-4card-ppc` and `hy4-2card`, whose pools it splits, and a 46-minute `hy4-2card` soak with it on was clean. Dynamic profiles need a separate change. |
| The first Flash-Next start after a reboot, or after another big model's load has pushed its n-gram table out of Windows' file cache, decodes more slowly until the table is cached again. On `flashnext-2card` right after a boot, decode was about 43% slower at first, about a second more a request. DeepSeek-V4.1's Engram lookups show the same (about 29 ms a call cold, 2.4 ms warm). Later requests run at the warm speed. | Windows n-gram placement | [n-gram placement and warming](SUPPORT.md#upstream-features) | open | Measure `ngram-warm: true` on the first start after a reboot, and re-warm a table after another model's load. |
| The Sandbox's DeepSeek-V4.1 two-card entry is `deepseek41-2card-oneproc`, one process. The Sandbox carries one-process profiles only (a fleet is one radiance process. One process a card needs a supervisor and a process for each card). The desktop app can load `deepseek41-2card` itself. A client that called the Sandbox's two-card DeepSeek model `deepseek41-2card` needs the new name. | Fleet scheduler and dashboard | [Sandbox profile](SERVER.md#sandbox-and-fleet) | preview | Carry one-process-a-card profiles in a fleet, then add them to the Sandbox. |
| A `--plan-only` start of a one-process-a-card profile with every GPU hidden (the host backend) starts its ranks, which refuse at declare and exit with status 1. One process refuses up front instead ("tp 2 needs 2 cards", status 2). Nothing is pinned or loaded either way. With the cards visible, plan-only reports as documented. | Process per card | [One process a card](SUPPORT.md#one-process-a-card-process-per-card) | open | Refuse a card count the backend cannot meet in the supervisor, before any rank starts. |
| HIP virtual memory with exactly one visible card (issue 2's default, used by model switching on one card) is not yet re-qualified on HIP 7.17 (ROCm 10.2.0). Its device tests last ran on HIP 7.16. | Windows HIP | [Issue 2 notes](#evidence-notes-for-numbered-issues) | open | Run the one-card device tests with virtual memory on, and a parking switch, on HIP 7.17. |
| Greedy text differs from 0.3.4 on several models, because of three upstream numeric changes. Two came in Radiance 2.5. (A) the IQR trellis prefill folds per-row scales exactly, and (B) the Gated DeltaNet RMS-norm rounds its bf16 output to nearest-even. They affect the Qwen3.5-family models (Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen3.8-Flash-Next) and the IQR trellis models (Hy4-flash, Inkling 2 Mini), and a build with both reverted matched 0.3.4 token for token. One came in 2.6. (C) with `deterministic` on, the IQR expert GEMM sums a multi-row step as a one-token step does (batch-invariant), which changes greedy text on the deterministic profiles including Hy4-flash, ERNIE-5.5, DeepSeek-V4.1 and GLM-5.3-Flash. Output stays fluent and repeats exactly. The following kept their 0.3.4 output — Gemma 4, the embedding, rerank and picture models and LTX-2.5's video. MiniCPM5 too, except one long prompt that 2.6 tokenizes one token longer (a likely tokenizer change, not confirmed). | Model numerics (upstream) | [Brilliance 0.4.0 release notes](https://github.com/adamczhang/Brilliance/releases/tag/v0.4.0) | explained | Compare again after the next upstream update. |
| Qwen4-35B-A3B's decode and prefill can pick different tokens where two nearly tie. Below 2,051 visible tokens its sparse attention keeps every key, but one-row decode and multi-row steps (prefill, a draft verify) use different kernels that sum in another order, as upstream documents for this model family. On the checked prompts prefill's first choice matched decode's at about 96-97% of positions (100% on Qwen3.8-27B). Greedy text with and without upstream's eager check is byte-identical. | Model numerics (upstream) | [Models and card counts](SUPPORT.md#models-and-card-counts) | explained | Compare the agreement tail against upstream on Linux. |
| Qwen4-35B-A3B is a preview. The recommended layouts handled text, tools, still images and video on R9700s. Under `draft-window: adaptive` (`qwen4-35b-1card-df2`, `qwen4-35b-2card-df2`, `qwen4-35b-1card-mtp`, `qwen4-35b-iq8r-df2-2card`) greedy text can vary between runs. `qwen4-35b-1card-df2-fixed` repeats exactly, including JSON-schema and tool replies. `qwen4-35b-iq8r-2card` and `qwen4-35b-iq4r-2card` keep 32 checkpoint slots (their containers' READMEs set 0, which reuses no prefix), and `qwen4-35b-iq8r-df2-2card` keeps the drafter's window in its slots. At two cards a repeated long prompt took 2,048 tokens from the cache on each. | Model qualification | [Models and card counts](SUPPORT.md#models-and-card-counts) | preview | Soak a one-card and a two-card profile. Check stops under load and extend picture coverage. |
| A two-card Qwen4-35B-A3B server's private bytes read both cards' VRAM plus about 5 GiB (HIP's virtual memory is off with more than one card, so Windows charges each VRAM allocation to the process's commit). It counts against the commit limit (RAM plus page file). Available fell only 3.6-5.4 GiB at the start. | Windows HIP memory accounting | [Models and card counts](SUPPORT.md#models-and-card-counts) | explained | Re-measure if the page file is small or HIP's virtual memory changes. |
| On ROCm 10.2 (HIP 7.17), Hy4-flash on four cards is slower than in 0.3.3. On `hy4-4card-dfly-u4`, with the cards' links the same, 0.4.0's release check measured prefill from 8K to 64K tokens about 8-12% slower than 0.3.3, single-stream decode about 8% and eight requests about 12% slower (0.4.0 is level with or faster than 0.3.4 on every figure). A ROCm 10.1 build measured 0.3.3's figures in 0.3.4's check. Flash-Next on four cards is not affected. | Windows HIP runtime | [Brilliance 0.4.0 release notes](https://github.com/adamczhang/Brilliance/releases/tag/v0.4.0) | open | Measure again on the next ROCm release, or bisect the HIP runtime change. |
| Four-card speed depends on the slowest card's link. On the test machine one card on a riser runs at PCIe 5.0 x4 or 4.0 x4, and at 4.0 long-prompt prefill on `flashnext-4card` is about 19% lower and eight-request throughput about 16% lower. | Multi-card performance | [Brilliance 0.3.4 release notes](https://github.com/adamczhang/Brilliance/releases/tag/v0.3.4) | explained | Give each four-card figure with its link state. |
| Decode on Windows trails Linux on the same machine where experts are read from host memory. Besides the pinned-memory reads, a per-step cost in Windows' launch path remains (DeepSeek-V4.1 two-card about 8% short, Hy4-flash two-card about 25%). | Windows HIP launch path | [Brilliance 0.3.4 release notes](https://github.com/adamczhang/Brilliance/releases/tag/v0.3.4) | open | Measure the launch path per step against Linux after each runtime change. |
| Earlier source variants of `ernie55-4card-ppc` and `glm53-flash-4card-ppc` reserved about 1 GiB extra on every card, moving about 1 GiB of experts per card into the pinned pool. Each worker saw its GPU as card 0. Current workers apply `card-headroom-mib` by original card number. | One process a card | [Per-card settings](SUPPORT.md#memory-limits-and-compatibility), [earlier measurements](PERFORMANCE.md#four-card-measurements-with-extra-vram-reserved) | explained | Check each worker's logged reserve when changing card order. |
| `rad-tune`, upstream's kernel-tuning tool, is left out of the Windows package. Windows Defender's machine-learning heuristic reports the HIP build of Radiance 2.5.0's `rad-tune.exe` as `Trojan:Win32/Phonzy.A!ml` and quarantines it on unpack. A custom scan of the 2.6.0 build found nothing, but the package still omits the tool. No profile, documented step or script uses it. A source build still installs it. | Windows packaging | [Brilliance 0.4.0 release notes](https://github.com/adamczhang/Brilliance/releases/tag/v0.4.0) | open | Check a later build of the tool against Defender before shipping it again. |
| In Krea 2 Turbo (`krea2-turbo-1card`) with `n` above 1, the pictures differ from the same seeds made one at a time (Krea's pictures depend on how many are made together). Use `n: 1` for reproducible pictures. | Image pipeline | [Models and card counts](SUPPORT.md#models-and-card-counts) | explained | Compare the same seeds at `n: 1` and `n: 4` with the same container upstream on Linux, and keep a regression fixture of the `n: 1` pictures. |
| In a HIP source build, ctest's kbench replays (`kbench`, `kbench_moe` and the 30 `kbench_model_*`) skip (exit 77) when no card is visible, instead of failing on the host backend. With a card they run. With a card, upstream's four Flash-Next replays (`kbench_model_qwen3.8-next-flash-*`) fail 20 `hc_read` cases by 2-5%. The harness's reference decodes the weight to a tensor, while libref and libavx read the E4M3 planes and agree to three digits, and the cards use the same planes. | Source build tests | [Building from source](https://github.com/adamczhang/Brilliance#building-from-source) | explained | Upstream's harness reading the E4M3 planes as the engine does. |

### First start after unpacking

Leave the server running while Windows Security checks a fresh copy. With default
cloud protection, Defender can upload new plugin DLLs for a verdict and hold the
load. Look for event 2050 in `Microsoft-Windows-Windows Defender/Operational`.
During the 2026.12.14 walkthrough with a concurrent build and test suite, the log
was quiet for about 142 s. The first start took 155 s and a later one took 4.8 s.

After 20 s of silence the console launcher or Desktop under **Starting the model**
shows “Windows Security is checking the new files. This happens once after unpacking
and can take a few minutes.” Logs, redirected output and services omit this notice.
At 120 s the first startup report explains the delay in place of a request for a
report. Once ready, `user\first-start.txt` records the copy. Later startups use
the usual report. Each new unpacked version can trigger a fresh check.

### Other programs using VRAM

The startup log lists programs, PIDs and MiB held on each serving card. In Windows
**Settings → System → Display → Graphics**, choose **Power saving** for a browser
or editor that can use another GPU, then restart that app.

If competing usage grows during load, the refusal names the programs and suggests
a reserve. On multiple cards adjust only the affected `memory.card-headroom-mib`
entry (`{CARD: MiB}`). With `expert_tiered` this leaves more resident experts on
the other cards. A `host admission (...): refused` message may list VRAM users too.
Its limit is host RAM. Less free VRAM can move more experts into host memory.
### Evidence notes for numbered issues

1. **Flash-Next lost writes.** Keep resend enabled. On two cards with host-resident
   experts, an all-reduce occasionally loses or misdirects a 64-byte GPU write
   to host memory. The cause below Brilliance remains open.
   - The default exact wire acknowledges each block and retries bad blocks.
     The opt-in upstream `tp-wire: wht6` also retries and stops at the limit.
     Earlier measurements put the cost near 4% for one stream and 2% for four.
     Prefill stayed unchanged.
   - `BRILLIANCE_AR_RESEND=0` disables retry. The exact wire still stops on
     failure. With `wht6` a lost write can then hang a request.
   - **A block that cannot be recovered stops the server** within about 2 s (30 s for a missing
     flag). The process exits with status 70, its last line `radiance: fatal:` naming the fault.
     The preview configures SCM to restart the service after a first failure. Recovery from this
     exit remains unverified under SCM. A hang that leaves the process running never triggers
     recovery (see "Hang detection" above). `/stats` (`host_mailbox`) counts faults and resends
     per collective.
     During prefill the failing step ends the request before sending any token.
     A fault affecting only a cancelled request stops the server before the next
     request runs.
   - The optional `BRILLIANCE_TP2_PIPELINE=1` prefill uses the same checks.
     Both exact and wht6 transfers retry lost writes and exit with status 70
     at the limit.
   - **The data slots use non-coherent memory** by default on two and four cards, for every
     model, which makes the fault rarer. The flags stay coherent. `BRILLIANCE_MAILBOX_MEM`
     overrides (`default` or `coherent` gives coherent slots).
   - **Four cards have the same protection** — the four-card host collectives (one-shot, gather
     and two-shot) check each block, re-send a wrong one and stop loudly past the limit.
     `BRILLIANCE_AR_RESEND=0` leaves only the stop. With every expert on the cards no real fault
     has been seen there. On Flash-Next at four cards the checks cost about 4% of single-stream
     decode, 4-5.5% at 4 and 8 streams, and 7-11% of prefill, against a build without them.
   - The minute log counts flag/ack re-stores when acknowledgements arrive
     slowly. These control words carry no data and do not count against the retry
     limit. With long prompts and 6,144-token steps, four-card counts were about
     six times the 2,048-token figures (tens of thousands every five minutes).
     Two-card counts stayed about the same.
2. **HIP virtual memory.** With exactly one visible device the engine uses
   elastic KV and parks models. Without host-backed mappings, parked weights
   must reload from their containers. Other allocations use a configured disk tier.
   A second visible device, including an integrated GPU, disables virtual memory.
   The launcher normally hides the integrated GPU. With multiple devices HIP
   commits the full reservation (rocm-systems#13232). KV is fixed at load and
   switching reloads files. `BRILLIANCE_VMM=0` disables VMM. Forcing `=1` on
   multiple devices is unqualified.
   - **Set `gpu-memory-mib` per model in a multi-card fleet.** Without VMM,
     the first claim is final. The default floor can be too small for tiered
     Flash-Next experts, resulting in “out of memory” even though a standalone
     load gets the full card. Upstream describes one model with static pools
     per card. This two-card example passed repeated switching, queued requests
     and refusal when the other model was pinned.

     ```yaml
     models:
       fn:
         model: D:/models/hf/StillDeadcode/qwen3.8-next-flash-iqr-v4/qwen3.8-next-flash-iqr-v4.rad
         tp: 2
         max-num-seqs: 4
         max-model-len: 32768
         placement: expert_tiered
         host-pool-mib: 16384
         gpu-memory-mib: 30720     # 30 GiB a card
       q27:
         model: D:/models/hf/StillDeadcode/qwen3.8-27b-iqr-v4/qwen3.8-27b-iq8r-v4.rad
         tp: 2
         max-num-seqs: 4
         max-model-len: 32768
         gpu-memory-mib: 28672     # 28 GiB a card
     ```

     The two claims together exceed a card, so the fleet holds one model at a time and a switch
     unloads one and loads the other.
3. **Pin limits.** Estimate a process's limit by dividing the shared memory
   budget (about half of RAM or more) by its visible GPU count, then subtracting
   2 GiB. The planner places overflow elsewhere. `BRILLIANCE_PIN_LIMIT_GIB` can
   only lower the limit. The engine caps larger values and logs both figures.
   Above the limit a pin can appear to succeed and the next GPU operation can
   hang. [One process per card](SUPPORT.md#one-process-a-card-process-per-card) gives
   each worker its card's full budget less 2 GiB, subject to whole-job checks.
4. **CPU operation.** Run `& ".\Brilliance Server.cmd" <profile> -Cpu`.
   This selects `BRILLIANCE_DEVICE=host`, hides all GPUs from HIP, sets
   `kernels: libavx,libref` and disables speculative decoding (issue 10).
   Without `-Cpu`, the launcher refuses a start with no usable GPU.
   Direct launches of the GPU build require the CPU kernels under `server:`
   and `HIP_VISIBLE_DEVICES=-1`. GPU kernels on CPU can report
   `rad_arch_declare returned invalid argument`. Leaving a GPU visible with
   CPU kernels alone gives “no device kernel”. CPU-only builds need no override.
5. **Drafting and greedy text.** EAGLE, MTP, DFlash2, DFly2 and DSpark can
   change wording at temperature zero. On the checks below counting answers
   matched and short arithmetic and facts stayed correct. Longer prose could
   diverge at a near-tie.
   - Verification sums up to eight rows in a different order from single-row
     decode. Some models amplify rounding, moving log-probabilities about
     0.05–0.5 nat. At a divergence, tokens could be up to about 1 nat apart.
     The effect was deterministic at fixed depth and agreed with upstream's
     account of rounding. Checks found no state or rollback error.
   - On 2026-12-13 every then-recommended profile ran greedy counting and
     prose prompts with log-probabilities, comparing drafting with `-Draft off`.
     - **Matching text** — `mistral-medium-35-4card` (EAGLE), `ornith-1.5-9b-1card`,
       `ornith-1.5-35b-1card`, `ornith-1.5-122b-4card`, `nemotron-bolt-74b-2card`,
       `nemotron-bolt-e4b-i8g-1card`, `ling-sante-w4a8-4card` and
       `glm53-flash-4card-ppc-decode-mtp` (MTP, 186 tokens identical, log-probabilities included). The DeepSeek-V4.1-Flash-1017 profiles
       had no drafter. These checks predate 1214.
     - **The same text only with `BRILLIANCE_EXACT_VERIFY=1`** — `hy4-4card-m410` (DFly2),
       `flashnext-2card` and `flashnext-4card` (MTP), earlier also `hy4-4card-dfly-u4` (10 of 10
       answers, tool calls included). On Flash-Next, long prompts (about 28K and 57K tokens) still
       parted with it, and requests that share a step change plain decoding as much (known issue 8).
     - **Different text even with `BRILLIANCE_EXACT_VERIFY=1`** — `ernie55-2card-iqr` and
       `ernie55-4card-iq3rs-ppc-dspark` (DSpark, seven deep), `qwen4-35b-1card-df2`,
       `qwen4-35b-1card-df2-fixed` and `qwen4-35b-1card-16g` (DFlash2), `qwen27-preview` (DFlash2),
       `inkling2-mini-iqr-v4-1card` (DFlash2), `ling-sante-exl3-m300-2card` (MTP) and
       `hy4-2card-m300` (DFly2). `ernie55-2card-iqr`'s and Qwen4's drafted text was byte-identical to
       Brilliance 0.4.6's, so this is not new. The four-card ERNIE profile's earlier identity checks
       (2026-12-06) used [different DSpark settings](SUPPORT.md#ernie-drafting-results).
   - **What `BRILLIANCE_EXACT_VERIFY=1` covers** (off by default) includes the IQR 5-bit row-scaled trellis
     layers, whose verify rows 5-8 then run as single-row decoding does, and short MoE gate/up
     batches in the decoding band (`libr4d` and the ERNIE plugin's copy). It does not touch
     attention, EXL3 or other expert formats, FP8 or int8 trunks, or other layers, so a model whose
     difference comes from there still parts. The cost was about 36-41% of DFlash2
     single-stream decode on Qwen3.8-27B IQ4R-L-V4, and 121 instead of 140 tok/s on
     `hy4-4card-dfly-u4` (87 with drafting off). Set it with `& ".\Brilliance Server.cmd" <profile> -Env BRILLIANCE_EXACT_VERIFY=1`.
     A `draft-suffix` step is not covered either. With the switch on, some short Flash-Next probes
     still parted from the head-only run.
   - **Run to run** — with an adaptive draft window (`draft-window: adaptive`), the depth follows each
     request's acceptance, so the same greedy request sent again can come back worded differently.
     On `qwen4-35b-1card-df2` one prompt sent five times, and on `inkling2-mini-iqr-v4-1card` one
     sent six times, came back in more than one wording within one load. On `ernie55-2card-iqr` the first three answers to one prompt varied and
     later ones matched `-Draft off`. That test used fixed expert placement. The profile now
     moves experts with demand. With placement and the window both fixed, the drafted text
     repeated in those tests, though it can still differ from
     `-Draft off`. `qwen4-35b-1card-df2-fixed` does, and so did a copy of `ernie55-2card-iqr` with
     `draft-window: fixed`.
   - **For repeatable text** — use `-Draft off` and set `deterministic: true` on profiles with
     tiered experts to remove both sources of variation. To keep drafting, use the `-fixed`
     variant where one ships (`qwen4-35b-1card-df2-fixed`), or `BRILLIANCE_EXACT_VERIFY=1` on the
     profiles listed as matching with it.
6. **The dashboard** reads card load and power only through the AMD driver's ADL. Windows' own GPU
   counters do not see HIP's work, so a card without ADL shows "not available on Windows" for them.
7. **Folder names outside the system code page.** `radiance.exe` and the package's scripts use
   UTF-8 throughout. The package was checked unpacked into, and serving from, a folder whose name
   has spaces and non-ASCII characters. Other tools (some archive and console tools) can still
   depend on the Windows version and the active code page. If one cannot unpack or reach such a
   folder, unpack with Explorer or another Unicode-capable ZIP tool.
8. **Flash-Next's output can change when requests share a step.** A request computed together with
   others in one step can get a slightly different next-token distribution than the same request
   sent alone, and identical requests in the same step can differ from each other, so sampled output
   varies more than temperature alone explains. Rounding accounts for this. The expert
   kernel takes a shorter path for an expert's last one or two rows, and other kernels choose their
   shape from the step's size. Upstream Radiance documents the same for batched requests. Flash-Next
   magnifies these last-bit differences more than most models. Qwen3.8-27B is barely affected.
   Sending one request at a time removes shared steps. Cache state still matters. A long prompt
   sent a second time and resumed from the prefix cache is computed in different chunks, and on two
   cards two long greedy prompts (about 28K and 57K tokens) came back with different reasoning text
   and the same final answer. To compare outputs, compare requests sent alone from the same cache
   state. Clients that send side requests of their own (titles, summaries) change what shares a
   step.
9. **An `exclusive` group can end up with both models resident** when a request loads one while
   the start-up warm-up is still loading the other. A partner still loading is not yet counted.
   This is upstream's fleet, on every platform. For strict turns, set `scheduler: warm-up: false`.
10. **MiniCPM5-2B IQ8R on CPU.** Use `-Cpu` to disable speculation for every
    model. For direct starts set `num-speculative-tokens: 0` in the model's YAML
    block. Command-line flags cannot replace that setting. The bundled DSpark
    drafter defaults to on and needs an INT8 norm missing from the CPU kernels,
    including upstream's. The error reads `no loaded kernel plugin declares op 'rmsnorm_had_quant_i8g'`.
    Plain decoding works on CPU. GPU runs can use the drafter.
11. **Leave CPUs free for the server.** Decoding needs only a few CPUs, but it needs them on time.
    With at least 8 of the machine's logical processors free, other work costs decode a few percent
    at most. When every logical processor is busy (a parallel build or test run with `-j` at the
    processor count or more), decode becomes 15-40 times slower, even though the server runs at
    Above Normal priority (`BRILLIANCE_PRIORITY`, the default). On a 32-thread machine, run builds
    and tests with `-j 24` or lower beside a serving card, or confine them to some cores (for
    example `start /affinity`, or a job object). `BRILLIANCE_PRIORITY=high` is available but was
    not measured against this. Never use realtime.
12. **Stopping four-card Flash-Next.** If a large build is active, let long
    prefill finish before stopping or keep CPU load light (issue 11).
    Enable the [stop journal](SUPPORT.md#stopping-a-multi-card-server) before launch.
    - A Ctrl-Break during a roughly 120K-token prefill with a large build and
      tests running once locked the test machine. The display went black,
      fans continued and a reset was necessary. Windows recorded no dump,
      TDR or hardware error. The event has not recurred. A possible split
      between ranks has since been fixed. Every rank now issues a released step.
    - With idle CPUs and journaling on, idle, mid-decode and mid-prefill stops
      passed. Prompts up to 200K finished within the 30 s drain. A 250K prompt
      exhausted it during prefill and the request ended. Every step stayed
      within bounds, all ranks left at the same step, streams drained, memory
      returned and exit status was 0. The longest stop took about 35 s. No
      driver, hardware or error events appeared. The concurrent-build case
      remains untested after the fix.
    - Requests finishing during the drain get a full answer. Interrupted
      requests receive HTTP 429 `server_overloaded` and can be retried after restart.
13. **Noise in Qwen-Image 2.1 edits.** Try another seed. On one GPU,
    `/v1/images/edits` at 1024×1024 produced saturated color noise for seed 7
    with two prompts. The other ten seeds in 1–11 were clean. Seed 7 also worked
    at the default 2048×2048 and other sizes. Checks ruled out decode, color,
    VAE, cached conditioning and attention. Linux behavior remains unknown.
14. **Historical DeepSeek 1017 tolerance.** These BF16 comparisons used the
    single-process two-card layout (now `deepseek41-2card-oneproc`) and four
    cards with drafting off. The results do not establish parity for 1214 or FP8
    DSpark. The earlier `deepseek41-2card` process-per-card profile matched
    greedy text within a 512-token prefill pass. On longer prompts its 2,048-token
    passes changed summation order. A 1,547-token prompt diverged at token 42
    on a near-tie.
    Across 96 teacher-forced positions, the median KL divergence at confident positions is 0.017
    and the top token agreed at 86, with two flips where default TP4 led by more than one nat
    (1.50 and 1.19 nats). Per-layer tracing of those two positions showed that the difference is
    expected BF16 rounding amplification across 40 layers. Graph and collective checks passed.
    - Each rank rounds its attention output projection's partial sum to bf16 before the exact
      all-reduce (TP2 sums two rounded partials, TP4 four), producing a 0.31% RMS difference at
      layer 0 from bit-identical inputs. DeepSeek's fp8 (E4M3) round trips and near-tied expert
      choices (6th-versus-7th router score gaps down to 2e-4, with the first expert swap at layer
      3 or 4) amplify that one-ulp difference across the trunk.
    - Every all-reduce is within 0.5 bf16 ulp of the exact sum of the ranks' partials on every
      layer in both layouts, every router selection matches an exact f64 reference, and device
      kernels agree with the reference kernels through layer 2.
    - Regrouping two experts between ranks within the same card count changes only how the bf16
      partials are grouped, yet diverges just as much. TP4 with two experts regrouped flips both
      confident positions to TP2's tokens, and the TP2-versus-TP4 KL at the two worst flips (0.91
      and 0.35) stays within the spread of same-layout regroupings (up to 1.05 and 0.45).
    - **Guidance** — the checkpoint sets no sampling defaults of its own. Send `temperature` with
      each request, and expect greedy text to differ token by token between TP2 and TP4 just as it
      can between two TP4 layouts.

[Back to the top](#troubleshooting-brilliance-on-windows) · [All guides](https://github.com/adamczhang/Brilliance#documentation) · Offline, open `README.txt`.
