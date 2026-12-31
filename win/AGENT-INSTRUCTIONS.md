# Operate Brilliance with a local agent

Use the installation the user named. Read the task and local operating rules
before starting a model. Record which processes you start and leave other
people's servers alone. The [Server guide](SERVER.md) covers interactive use.

## Check the GPU before choosing a download

Identify the intended adapter by model and PCI bus. Confirm with the user if
the choice is unclear. Full and Server ship RDNA 4 GPU kernels (`gfx1200` and
`gfx1201`). For an RX 7000 desktop GPU, stop before installing either package
for GPU use, downloading weights or starting a model.

- Check the [card list and build steps](https://github.com/adamczhang/Brilliance/blob/v2026.12.31/README.md#rdna-3-on-windows).
  RX 7900 XTX, XT or GRE uses `gfx1100`. RX 7800 XT or 7700 XT uses `gfx1101`.
  RX 7600, 7600 XT or 7650 GRE uses `gfx1102`. Do not guess a target for an
  unlisted GPU, integrated graphics or a mixed-card setup.
- RDNA 3 is experimental on one card. Ask before downloading tools or building.
  Use the matching release source in a separate folder. From that folder use
  `.\win\serve.cmd -ListProfiles` and `-ProfileInfo`. The package commands below
  apply only to a packaged installation. Never copy DLLs between builds.
- Confirm the profile's kernel requirements and VRAM budget. A profile listing
  alone is not proof of GPU execution. Verify the selected device, `libr3d`
  and an actual model response before reporting success. Ask before switching
  to CPU mode if GPU operation is unavailable.

## Choose the release asset

For a manual RDNA 4 install, use `-win64-full.zip` for Desktop or
`-win64-server.zip` for a server without Desktop. Check the matching
`.sha256` before extracting into a new folder. The plain `-win64.zip`
is reserved for the Brilliance 2 updater in this release. GitHub's
source archives require compilation. For RDNA 3 follow the source
instructions above, even if the user wants to serve an API.

## Find the active package

Open PowerShell in the installation root. Both editions have `Brilliance Server.cmd`,
`Updater.exe` and private Python. Full also has `Brilliance Desktop.exe`. Desktop
can use a different local engine. Check the selected engine folder before acting.
Each updater maintains its own complete installation.

```powershell
$active = if (Test-Path -LiteralPath .\current) { '.\current' } else { '.' }
$python = Join-Path $active 'runtime\python\python.exe'
$manage = Join-Path $active 'engine\manage.py'
& ".\Brilliance Server.cmd" -Setup -Show
& ".\Brilliance Server.cmd" -Help
```

On a fresh extraction `bin`, `engine`, `runtime`, `profiles`, `tools`,
`libexec\brilliance` and `docs` are in the root. After an update `current` points
to the active package under `versions`. Keep using the root launcher for profiles,
`-Setup` and [updates](SERVER.md#update). Run [management commands](SERVER.md#management-commands)
with the active Python and manager paths above. Leave the working directory at
the root. Recompute the paths after updates.

Settings live in `user\settings.json` and custom profiles in `user\profiles\`.
A custom profile can override a shipped profile of the same name. Only change
user files when the task calls for it. Leave packaged files, manifests, junctions,
version directories and model weights intact.

## Choose a model and cards

Use [offline profile discovery](SERVER.md#find-a-profile-offline) before
planning a launch. `-ListProfiles` accepts optional search text.
`-ProfileInfo` accepts a name or YAML path. Check the resolved file for a
user override. The earlier names in recommendations still work. Confirm
actual [expert placement and transfers](SUPPORT.md#check-which-tiers-ran)
from the server when reporting results.

1. Match the task to `libexec\brilliance\recommended.json` in the active package
   and the [capability and memory table](SUPPORT.md#at-a-glance). For a first
   text request use MiniCPM5-2B. Check that the intended AMD cards and port are
   free. Select cards by PCI bus, for example `-Bus 3` or `-Bus 3,9`.
2. Check the user's model paths and the store reported by `-Setup -Show`.
   Reuse an existing file in place. Review the actual YAML and its fetch markers,
   including any drafter, template, adapter or sidecar.
3. **Ask before downloading.** Name the file, repository and size for each
   download. For the starter model these are `minicpm5-2b-iq8r.rad`,
   `StillDeadcode/minicpm5-2b-iq8r` on Hugging Face and 3.04 GiB.
   `-Fetch -WhatIf` can contact the repository for metadata. After approval,
   `-Fetch` downloads, verifies and normally starts the server. `-Fetch -Check`
   can still download files. With `-Model <path> -Fetch`, the
   launcher fetches only declared companions.
4. Keep the listener local unless the user requests [network access](SERVER.md#serve-a-private-network).
   Preserve the user's authentication policy. An API key grants administration.
   Never put credentials in prompts, command arguments, logs or reports.
   Ask before changing drivers, tuning, firewall rules or network exposure.

## Start, verify and stop

### Inspect the planned start

Substitute the actual local file, bus and port. Run the checks separately.
Review the effective model, companions, selected card, host, port and key source.
`-NoPrompt` suppresses questions. A missing drafter can trigger a repository
metadata lookup and leave speculation disabled. Missing required companions
can block startup.

```powershell
$model = 'C:\Models\minicpm5-2b-iq8r.rad'
$launch = @('minicpm5-2b-1card', '-Model', $model, '-Bus', '3',
            '-Listen', 'local', '-Port', '8000', '-NoPrompt')
& ".\Brilliance Server.cmd" @launch -Check
if ($LASTEXITCODE -ne 0) { throw 'Configuration check failed' }
& ".\Brilliance Server.cmd" @launch -WhatIf
if ($LASTEXITCODE -ne 0) { throw 'Review the launch plan' }
```

### Choose one start mode

For a foreground run use `& ".\Brilliance Server.cmd" @launch`. Keep that console
open, check the API from a second shell and stop with Ctrl-C or Ctrl-Break once.
The Command Prompt form is `"Brilliance Server.cmd" <profile> [switches]`.

For automation, use a unique writable log path and capture standard output alone.
The launch report goes to standard error. Keep `!` and `%` out of the package,
profile and log paths.

```powershell
$log = Join-Path $PWD "radiance-$([guid]::NewGuid()).log"
$server = & ".\Brilliance Server.cmd" @launch -Background -Log $log
if ($LASTEXITCODE -ne 0 -or "$server" -notmatch '^[1-9]\d*$') {
    throw "Launch failed. Review the launch report and $log"
}
$process = Get-Process -Id $server -ErrorAction Stop
$started = $process.StartTime
```

Retain the returned server or supervisor ID, start time, log path and port.
Never use PowerShell's `$PID` as the server ID. It identifies the current shell.

### Confirm readiness and a real response

Use a bounded wait appropriate to the model. This example allows two minutes
for the local starter profile. On timeout, inspect the log.
The process continues running.

```powershell
$base = 'http://127.0.0.1:8000'
$deadline = (Get-Date).AddMinutes(2)
$ready = $false
while ((Get-Date) -lt $deadline -and -not $process.HasExited) {
    try {
        $health = Invoke-RestMethod "$base/health" -TimeoutSec 3 -ErrorAction Stop
        if ($health.status -eq 'ok') {
            $ready = $true
            break
        }
    } catch {
        if ($_.Exception.Response) { break }
    }
    Start-Sleep -Seconds 2
}
if (-not $ready) { Get-Content -LiteralPath $log -Tail 30 }
```

If ready, check the listener in the log and follow the
[request example](SERVER.md#check-a-request). Confirm the expected ID in
`/v1/models` and a usable answer to one small supported request. Use the actual
address and client credentials. A PID or a successful health probe alone cannot
establish that the requested model serves.

### Drain your background process

Unless the user wants the server left running, clean up after the request,
including on failure. In the same shell, verify process identity before signaling.
Use the supervisor PID for one process per card. For a registered service follow
the [service procedure](SERVER.md#expected-service-behavior).

```powershell
if (-not $process.HasExited) {
    $live = Get-Process -Id $server -ErrorAction Stop
    if ($live.StartTime -ne $started) { throw 'Process ID changed hands' }
    & $python -I -B $manage stop -ProcessId $server
    if ($LASTEXITCODE -ne 0) { throw "Check the drain in $log" }
}
Get-Content -LiteralPath $log -Tail 12
```

Send one signal. Confirm exit and check the final `radiance exit status`.
Exit 3 from `stop` means the server or a rank was still running. Never force-kill
a server. Preserve the log and ask the user before further action on a stall.
If asked to keep serving, report the URL, model ID, PID, log and stop procedure.

## Logs and support

Foreground output stays in the console. Without `-Log`, background output goes
to `radiance-<profile>.log` in the configured log folder or the working directory.
Desktop keeps state under `user\dashboard\` and writes `user\dashboard\companion.log`.

If requested, prepare a redacted local report from the captured log.

```powershell
& $python -I -B $manage support -Prepare -Log $log
```

Review the files for private content. Ask before uploading or otherwise sharing
a report. See the [support report guide](TROUBLESHOOTING.md#diagnostics-and-support-reports).
