#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: stop a radiance server gracefully -- Ctrl-Break to its console -- and wait for it.
.DESCRIPTION
  radiance sends it (radiance --send-ctrl-break PID, win\os\os.h): in a hidden console of its own
  it leaves that console, attaches to the server's, shields itself and sends CTRL_BREAK_EVENT to
  every process on that console. The engine's handler (os::on_terminate) takes it as SIGTERM: it
  drains in-flight requests, frees its pools and exits. Only Ctrl-Break is ever sent. (A
  PowerShell helper compiled those console calls into itself before, which antivirus heuristics
  flag; issue #7.)

  Ctrl-Break, not Ctrl-C: a process inherits "Ctrl-C ignored" from whatever started it (a shell
  started in a process group of its own passes it to every descendant), and such a server never
  sees a Ctrl-C. Ctrl-Break cannot be ignored that way. Seen 2026-11-16: a server started from an
  agent's shell ignored the Ctrl-C and kept serving.

  Nothing is force-killed: a server still alive after -WaitS is reported (exit code 3) and left
  for a person to decide about.

  A process-per-card job (core/ppc/supervise.h): give the supervisor's id. Its rank processes share
  its console, so the one Ctrl-Break reaches them all: the supervisor and the followers ignore it,
  rank 0 drains and then tells the followers to stop, and the supervisor exits once every rank has.
  The ranks are listed first and checked again at the end; one still running is reported, never
  killed.

  The radiance that sends it: -Exe, else the package's bin\radiance.exe beside tools\, else the
  server's own executable, else the source tree's build-win\hip or build-win\host; the first that
  takes --send-ctrl-break (a radiance built before it does not).
.EXAMPLE
  powershell -File win\tools\stop-server.ps1 -ProcessId 1234
#>
param([Parameter(Mandatory)][int]$ProcessId, [int]$WaitS = 120, [string]$Exe = '')
$list = @('-ProcessId', "$ProcessId", '-WaitS', "$WaitS")
if ($Exe) { $list += @('-Exe', $Exe) }
$root = Split-Path -Parent $PSScriptRoot
foreach ($version in 'current','current.old') {
  if (Test-Path -LiteralPath "$root\$version" -ErrorAction Stop) {
    $root = Join-Path $root $version
    if (-not (Test-Path -LiteralPath "$root\engine\forward.ps1" -PathType Leaf)) {
      [Console]::Error.WriteLine("Missing $root\engine\forward.ps1. Run Updater.exe -Recovery -Repair.")
      exit 1
    }
    break
  }
}
& "$root/engine/forward.ps1" stop @list
exit $LASTEXITCODE
