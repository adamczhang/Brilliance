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
$ErrorActionPreference = 'Continue'
if (-not (Get-Process -Id $ProcessId -ErrorAction SilentlyContinue)) { "stop: $ProcessId is not running"; exit 0 }
# A process-per-card supervisor's rank processes: its radiance.exe children.
$ranks = @(Get-CimInstance Win32_Process -Filter "ParentProcessId=$ProcessId AND Name='radiance.exe'" -ErrorAction SilentlyContinue | ForEach-Object { $_.ProcessId })
if ($ranks.Count) { "stop: $ProcessId supervises $($ranks.Count) rank process(es): $($ranks -join ', ')" }

# Each runs hidden in a console of its own, as the helper did: radiance leaves it before attaching to
# the server's. Asked with no process id, a radiance that takes --send-ctrl-break exits 1 (usage);
# an older one refuses the flag with 2.
# The shell start makes no zone check (SEE_MASK_NOZONECHECKS=1, issue #22): a package unpacked with
# Explorer from a downloaded ZIP marks radiance.exe as from the internet, and the check's "Open File -
# Security Warning" would be created hidden in a hidden caller (the validation kit's stop step) and
# wait forever, with the server never told to stop.
function Start-Radiance([string]$exe, [string]$argLine) {
  $savedZone = [Environment]::GetEnvironmentVariable('SEE_MASK_NOZONECHECKS', 'Process')
  [Environment]::SetEnvironmentVariable('SEE_MASK_NOZONECHECKS', '1', 'Process')
  try {
    $p = Start-Process -FilePath $exe -ArgumentList $argLine -WindowStyle Hidden -PassThru -Wait
  } finally {
    # [NullString]::Value removes an unset one: PowerShell passes $null as '', which PowerShell 7.5
    # (.NET 9) would keep as an empty variable (discussion #21; settings.ps1, Set-BrlProcessEnv).
    if ($savedZone) { [Environment]::SetEnvironmentVariable('SEE_MASK_NOZONECHECKS', $savedZone, 'Process') }
    else { [Environment]::SetEnvironmentVariable('SEE_MASK_NOZONECHECKS', [NullString]::Value, 'Process') }
  }
  return $p.ExitCode
}
$candidates = New-Object System.Collections.Generic.List[string]
if ($Exe) {
  if (-not (Test-Path -LiteralPath $Exe -PathType Leaf)) { "stop: -Exe ${Exe}: no such file"; exit 1 }
  $candidates.Add((Resolve-Path -LiteralPath $Exe).Path)
} else {
  $candidates.Add((Join-Path $PSScriptRoot '..\bin\radiance.exe'))
  $own = $null
  try { $own = (Get-Process -Id $ProcessId -ErrorAction Stop).Path } catch { }
  if ($own -and [IO.Path]::GetFileName($own) -eq 'radiance.exe') { $candidates.Add($own) }
  foreach ($f in 'hip', 'host') { $candidates.Add((Join-Path $PSScriptRoot "..\..\build-win\$f\bin\radiance.exe")) }
}
$sender = $null
foreach ($c in $candidates) {
  if (-not (Test-Path -LiteralPath $c -PathType Leaf)) { continue }
  if ((Start-Radiance $c '--send-ctrl-break') -eq 1) { $sender = [IO.Path]::GetFullPath($c); break }
}
if (-not $sender) {
  "stop: no radiance.exe that takes --send-ctrl-break (looked at: $(($candidates | ForEach-Object { [IO.Path]::GetFullPath($_) }) -join '; ')). Build radiance, or give one with -Exe. Nothing was sent."
  exit 1
}
$code = Start-Radiance $sender "--send-ctrl-break $ProcessId"
if ($code -ne 0) { "stop: radiance --send-ctrl-break could not reach $ProcessId's console (exit ${code}: 2 attach, 4 send, 5 shield; $sender)"; exit 1 }
"stop: Ctrl-Break to $ProcessId's console (radiance --send-ctrl-break, $sender)"
$t0 = Get-Date
while (((Get-Date) - $t0).TotalSeconds -lt $WaitS -and (Get-Process -Id $ProcessId -ErrorAction SilentlyContinue)) { Start-Sleep -Milliseconds 250 }
if (Get-Process -Id $ProcessId -ErrorAction SilentlyContinue) {
  "stop: $ProcessId still running after $WaitS s. Not killed; ask the user."
  exit 3
}
"stop: $ProcessId exited in {0:N1} s" -f ((Get-Date) - $t0).TotalSeconds
$left = @($ranks | Where-Object { Get-Process -Id $_ -ErrorAction SilentlyContinue })
if ($left.Count) {
  "stop: rank process(es) $($left -join ', ') still running after their supervisor left. Not killed; ask the user."
  exit 3
}
exit 0
