# brl-stacks, the stacks of a process that stopped making progress

Capture the stacks **while the server is still running**. Both Full and Server
include `bin\brl-stacks.exe`. Full also includes link maps and a Python
script for resolving frames in the launcher, engine and rank modules.

Use this when a request stops advancing or shutdown does not finish. On Windows,
`/health` can still say `ok` during a stall. The stall watch needs a host thread
waiting on the GPU with no detected progress for 60 seconds before `/health`
reports HTTP 503 and `"status":"stuck"`. This signal alone leaves the server
running. The step watchdog shows only the step thread.

## Find the server process

Open PowerShell in the active package folder, either the extracted folder or
`current` after an update. For a Windows service running as LocalSystem, use
an elevated PowerShell.

```powershell
Get-Process -Name radiance | Select-Object Id, StartTime, Path
```

Match the process ID (PID) to the one printed by `-Background`. If you use
one process per card, the startup log lists the rank PIDs. Capture the supervisor
and each affected rank separately. Check the path and start time before choosing
a PID, especially if you run several servers.

## Save the stacks in either edition

Replace `1234` with the PID. Use a different filename for each capture.

```powershell
$serverId = 1234
$raw = Join-Path $env:TEMP "stacks-$serverId.txt"
.\bin\brl-stacks.exe $serverId | Out-File -Encoding utf8 -FilePath $raw
Get-Content -Encoding utf8 -LiteralPath $raw
```

The tool briefly suspends each accessible thread, walks up to 64 frames and
resumes it before looking up symbols. It leaves the process running. Check the
final thread count and PID. A `thread N: cannot open (error E)` line or an
empty thread section indicates an incomplete capture. If the process cannot
be opened, check the PID and your access rights.

Use `Out-File -Encoding utf8` in Windows PowerShell 5.1. Its `>` operator writes
UTF-16, which the resolver cannot read. In Command Prompt you can use
`bin\brl-stacks.exe 1234 > stacks.txt`.

## Resolve function names in Full

Use the maps only for `bin\radiance.exe` and its DLLs from the same build. The supervisor
at `runtime\brt\radiance.exe` has the same filename but different code. Applying
the launcher map to it can give plausible but wrong function names. Keep the raw capture
for that supervisor and for any process in Server.

For a matching process in Full, continue in the same PowerShell window.

```powershell
$resolved = Join-Path $env:TEMP "stacks-$serverId-resolved.txt"
$maps = @('bin\radiance.map') + @(Get-ChildItem -LiteralPath bin -Filter 'brl_*.map' -File | ForEach-Object FullName)
.\runtime\python\python.exe -I -B libexec\brilliance\resolve-stacks.py $raw @maps |
    Out-File -Encoding utf8 -FilePath $resolved
Get-Content -Encoding utf8 -LiteralPath $resolved
```

The raw frames show `module+offset` and the nearest symbol Windows can find.
Brilliance ships `radiance.exe` without a PDB. The resolver matches each map to its module
by name and leaves frames from other modules alone. For
`amdhip64_7.dll`, a distant export such as `hipProfiler...+0x3677a` gives little
information about the actual HIP call.

For example, an earlier Flash-Next run with two cards stalled after a lost
write. Both ranks waited in `hipEventSynchronize` under `Ctx::host_join_wait`
and the step thread waited at the drafter's rank barrier. Windows showed idle
GPU engines. Those counters can miss HIP work, so include the stacks and logs.

## Stop and report the stall

For a background server, use the original server PID for Ctrl-Break. If you
captured a rank last, set `$serverId` back to the supervisor PID first.

```powershell
.\runtime\python\python.exe -I -B engine\manage.py stop -ProcessId $serverId
```

For Desktop or a Windows service, use its normal stop control. If shutdown
stalls, leave the process alone. Never force a GPU process to end. Save your
work and restart Windows if it stays stuck.

Review the text before attaching it to a
[bug report](https://github.com/adamczhang/Brilliance/issues/new?template=bug_report.yml).
Thread names and loaded modules can reveal private details. Share the resolved
capture if available, otherwise the raw text. Include the package version,
profile, affected ranks, last log messages and what stopped progressing.

## Build the tool from source

Windows builds include `brl-stacks`. The tool uses Win32 without HIP. To build
just the executable from the repository root with the configured toolchain,
run these commands.

```powershell
. .\win\env.ps1
& "$env:HIP_CLANG_PATH\clang++.exe" -O1 -std=c++17 win\tools\stacks\brl-stacks.cpp -o brl-stacks.exe
```

The regular build creates a map beside the launcher and each rank DLL
at link time. The resolver uses only the Python standard library.

Back to Troubleshooting · Open `docs\TROUBLESHOOTING.md` offline or [read Troubleshooting online](https://github.com/adamczhang/Brilliance/blob/main/win/TROUBLESHOOTING.md).
