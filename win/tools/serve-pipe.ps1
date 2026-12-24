#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance (0.4.2): start or stop a 2xTP2 pipeline -- two radiance stages and the
  proxy in front of them.
.DESCRIPTION
  The pipeline prototype (hugypufy's pp2xtp2, ported to Windows)
  serves one model from two processes: stage 0 holds the first layers and plans every step, stage 1
  the rest, the head and the drafter. This script starts them one after the other through serve.ps1
  -Background (each in a hidden console of its own, so tools\stop-server.ps1 stops it with
  Ctrl-Break), with the stage, the cut and a job name of their own in their environment, and then
  tools\pipe_proxy.py, which sends every request to both stages and answers with stage 1's.

    stage 0   -First buses, port -Port + 1, log <LogDir>\stage0.log
    stage 1   -Last buses,  port -Port + 2, log <LogDir>\stage1.log
    proxy     port -Port (loopback; -Listen to change), log <LogDir>\proxy.log

  The second stage starts only once the first is listening and -StaggerS more seconds have passed
  (90 s by default, to give the first stage time to settle). If either stage does not come up, every
  stage already started is stopped with Ctrl-Break and the script fails.

  -Stop stops the proxy first (no new requests), then stage 1, then stage 0, each with Ctrl-Break
  through stop-server.ps1, which waits for the process and never force-ends it. A stage that sees
  the other one leave fails its waits and exits on its own as well.

  The state of a running pipeline is <LogDir>\..\pipe-<Port>.json (or -State).
.EXAMPLE
  .\tools\serve-pipe.ps1 -Profile flashnext-pp2tp2 -First <first-pair-buses> -Last <last-pair-buses> -Model <model-path>
  .\tools\serve-pipe.ps1 -Stop
#>
[CmdletBinding()]
param(
  [string]$Profile = '',
  [string]$First = '',
  [string]$Last = '',
  [int]$Port = 8000,
  [int]$Cut = 0,
  [string]$Exe = '',
  [string]$LogDir = '',
  [string]$State = '',
  [string]$Listen = '127.0.0.1',
  [string]$Python = 'python',
  [int]$StaggerS = 90,
  [int]$WaitS = 900,
  [string[]]$Env = @(),
  [switch]$Stop,
  [string]$Model = ''
)
$ErrorActionPreference = 'Stop'
$win = Split-Path -Parent $PSScriptRoot
$ps = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
if (-not $LogDir) { $LogDir = Join-Path $win "logs\pipe-$Port" }
$LogDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($LogDir)
if (-not $State) { $State = Join-Path (Split-Path -Parent $LogDir) "pipe-$Port.json" }

function Now { Get-Date -Format 'h:mm:ss tt' }
function Read-Shared([string]$Path) {
  try { $fs = [IO.File]::Open($Path, 'Open', 'Read', 'ReadWrite'); $sr = New-Object IO.StreamReader($fs); $t = $sr.ReadToEnd(); $sr.Close(); $t } catch { '' }
}
function Stop-Stage([int]$ProcessId, [string]$What) {
  if (-not $ProcessId) { return }
  if (-not (Get-Process -Id $ProcessId -ErrorAction SilentlyContinue)) { "serve-pipe: $What ($ProcessId) is not running"; return }
  "serve-pipe: $(Now) stopping $What ($ProcessId) with Ctrl-Break"
  $sa = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $PSScriptRoot 'stop-server.ps1'), '-ProcessId', "$ProcessId")
  if ($Exe) { $sa += @('-Exe', $Exe) }
  & $ps @sa
}

if ($Stop) {
  if (-not (Test-Path $State)) { "serve-pipe: no pipeline state at $State"; exit 0 }
  $s = Get-Content -Raw $State | ConvertFrom-Json
  # The proxy is a Python process with no card: stopping it ends nothing on a GPU.
  if ($s.proxy -and (Get-Process -Id $s.proxy -ErrorAction SilentlyContinue)) {
    "serve-pipe: $(Now) stopping the proxy ($($s.proxy))"
    Stop-Process -Id $s.proxy -ErrorAction SilentlyContinue
  }
  Stop-Stage $s.stage1 'stage 1'
  Stop-Stage $s.stage0 'stage 0'
  $left = @(@($s.stage0, $s.stage1) | Where-Object { $_ -and (Get-Process -Id $_ -ErrorAction SilentlyContinue) })
  if ($left.Count) { "serve-pipe: still running: $($left -join ', ') -- left for a person to decide about (nothing is force-ended)"; exit 3 }
  Remove-Item $State -ErrorAction SilentlyContinue
  "serve-pipe: $(Now) stopped"
  exit 0
}

if (-not $Profile -or -not $First -or -not $Last) { throw 'serve-pipe: -Profile, -First and -Last are needed (or -Stop)' }
if ($Profile -match '^experimental[\\/]([a-z0-9][a-z0-9._-]*)$') { $Profile = $Matches[1] }
$yaml = $Profile
if (-not (Test-Path $yaml)) { $yaml = Join-Path $win "profiles\$Profile" }
if (-not (Test-Path $yaml)) { $yaml = Join-Path $win "profiles\$Profile.yaml" }
if (-not (Test-Path $yaml)) { $yaml = Join-Path $win "profiles\red\$Profile" }
if (-not (Test-Path $yaml)) { $yaml = Join-Path $win "profiles\red\$Profile.yaml" }
if (-not (Test-Path $yaml)) { throw "serve-pipe: no profile $Profile" }
$yaml = (Resolve-Path $yaml).Path
if ((Get-Content -Raw $yaml) -notmatch 'RADIANCE_PIPE_REQUIRED=1') { throw "serve-pipe: $yaml is not a pipeline profile (no RADIANCE_PIPE_REQUIRED=1 line)" }
if ($Model) {
  if (-not (Test-Path -LiteralPath $Model -PathType Leaf)) { throw "serve-pipe: no model file $Model" }
  $Model = (Resolve-Path -LiteralPath $Model).Path
}
$pythonExe = (Get-Command $Python -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1).Source
if (-not $pythonExe) { throw "serve-pipe: Python 3 is required for the proxy. Give its executable path with -Python." }
if (Test-Path $State) {
  $s = Get-Content -Raw $State | ConvertFrom-Json
  if (@(@($s.stage0, $s.stage1, $s.proxy) | Where-Object { $_ -and (Get-Process -Id $_ -ErrorAction SilentlyContinue) }).Count) {
    throw "serve-pipe: a pipeline on port $Port is running ($State): stop it first (-Stop)"
  }
}
foreach ($p in @($Port, ($Port + 1), ($Port + 2))) {
  if (Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue) { throw "serve-pipe: port $p is in use" }
}
New-Item -ItemType Directory -Force $LogDir | Out-Null
$job = "p$Port-" + (Get-Date -Format 'yyyyMMddHHmmss')
$st = [ordered]@{ job = $job; port = $Port; profile = $yaml; first = $First; last = $Last; logdir = $LogDir; stage0 = 0; stage1 = 0; proxy = 0 }
function Save-State { ($st | ConvertTo-Json) | Out-File -Encoding ascii $State }

function Start-Stage([int]$Stage, [string]$Bus, [int]$StagePort) {
  $log = Join-Path $LogDir "stage$Stage.log"
  $envs = @("RADIANCE_PIPE_STAGE=$Stage/2", "BRILLIANCE_PIPE_JOB=$job", "BRILLIANCE_PIPE_LOG=$(Join-Path $LogDir "stage$Stage")")
  if ($Cut -gt 0) { $envs += "RADIANCE_PIPE_CUT=$Cut" }
  $sa = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $win 'serve.ps1'), $yaml, '-Bus', $Bus,
          '-Port', "$StagePort", '-Background', '-NoPrompt', '-Log', $log, '-Env', (($envs + $Env) -join ','))
  if ($Model) { $sa += @('-Model', $Model) }
  if ($Exe) { $sa += @('-Exe', $Exe) }
  Write-Host "serve-pipe: $(Now) stage $Stage on buses $Bus, port $StagePort (log $log)"
  $out = & $ps @sa 2>&1
  $out | Out-File -Encoding ascii (Join-Path $LogDir "stage$Stage-serve-ps1.txt")
  $pl = @($out | ForEach-Object { "$_".Trim() } | Where-Object { $_ -match '^\d+$' } | Select-Object -Last 1)
  if (-not $pl.Count) { throw "serve-pipe: stage $Stage did not start (see $(Join-Path $LogDir "stage$Stage-serve-ps1.txt"))" }
  $id = [int]$pl[0]
  $t0 = Get-Date
  while (((Get-Date) - $t0).TotalSeconds -lt $WaitS) {
    $t = Read-Shared $log
    if ($t -match 'listening on') { Write-Host "serve-pipe: $(Now) stage $Stage listening ($id) after $([int]((Get-Date) - $t0).TotalSeconds) s"; return $id }
    if ($t -match 'exit status' -or -not (Get-Process -Id $id -ErrorAction SilentlyContinue)) { break }
    Start-Sleep 1
  }
  Write-Host "serve-pipe: stage $Stage did not come up: $(((Read-Shared $log).TrimEnd() -split "`n" | Select-Object -Last 3) -join ' | ')"
  return -$id
}

$failed = $false
try {
  $id0 = Start-Stage 0 $First ($Port + 1)
  $st.stage0 = [Math]::Abs($id0); Save-State
  if ($id0 -le 0) { $failed = $true; throw 'stage 0' }
  if ($StaggerS -gt 0) { "serve-pipe: $(Now) waiting $StaggerS s before stage 1 (one big load at a time)"; Start-Sleep $StaggerS }
  if (-not (Get-Process -Id $st.stage0 -ErrorAction SilentlyContinue)) { $failed = $true; throw 'stage 0 ended while stage 1 waited' }
  $id1 = Start-Stage 1 $Last ($Port + 2)
  $st.stage1 = [Math]::Abs($id1); Save-State
  if ($id1 -le 0) { $failed = $true; throw 'stage 1' }
  $pa = "`"$(Join-Path $PSScriptRoot 'pipe_proxy.py')`" --port $Port --first $($Port + 1) --last $($Port + 2) --listen $Listen --log `"$(Join-Path $LogDir 'proxy.log')`""
  $pp = Start-Process -FilePath $pythonExe -ArgumentList $pa -WindowStyle Hidden -PassThru
  $st.proxy = $pp.Id; Save-State
  for ($i = 0; $i -lt 50 -and -not (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue); $i++) { Start-Sleep -Milliseconds 200 }
  if (-not (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)) { $failed = $true; throw "the proxy did not listen on $Port (see $(Join-Path $LogDir 'proxy.log'))" }
  "serve-pipe: $(Now) pipeline $job serving on ${Listen}:$Port (stage 0 $($st.stage0), stage 1 $($st.stage1), proxy $($st.proxy)); state $State"
} catch {
  "serve-pipe: $(Now) failed: $($_.Exception.Message); stopping what started"
  if ($st.proxy) { Stop-Process -Id $st.proxy -ErrorAction SilentlyContinue }
  Stop-Stage $st.stage1 'stage 1'
  Stop-Stage $st.stage0 'stage 0'
  exit 1
}
exit 0
