#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance (0.4.2): start or stop a 2xTP2 pipeline -- two radiance stages and the
  proxy in front of them.
.DESCRIPTION
  The pipeline prototype (hugypufy's pp2xtp2, ported to Windows)
  serves one model from two processes: stage 0 holds the first layers and plans every step, stage 1
  the rest, the head and the drafter. This script starts them one after the other through the Python
  management CLI with -Background (each in a hidden console of its own, so tools\stop-server.ps1 stops it with
  Ctrl-Break), with the stage, the cut and a job name of their own in their environment, and then
  tools\pipe_proxy.py, which sends every request to both stages and answers with stage 1's.

    stage 0   -First buses, port -Port + 1, log <LogDir>\stage0.log
    stage 1   -Last buses,  port -Port + 2, log <LogDir>\stage1.log
    proxy     port -Port (loopback; -Listen to change), log <LogDir>\proxy.log

  The second stage starts only once the first is listening and -StaggerS more seconds have passed
  (90 s by default, to give the first stage time to settle). If either stage does not come up, every
  stage already started is stopped with Ctrl-Break and the script fails.

  -Stop stops the proxy first (no new requests), then stage 1, then stage 0, each with Ctrl-Break
  through the management CLI, which waits for the process and never force-ends it. A stage that sees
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
  [string]$Python = '',
  [int]$StaggerS = 90,
  [int]$WaitS = 900,
  [string[]]$Env = @(),
  [switch]$Stop,
  [string]$Model = ''
)
$list = @('-Port', "$Port", '-Cut', "$Cut", '-StaggerS', "$StaggerS", '-WaitS', "$WaitS")
foreach ($name in 'Profile', 'First', 'Last', 'Exe', 'LogDir', 'State', 'Listen', 'Python', 'Model') {
  if ($PSBoundParameters[$name]) { $list += @("-$name", $PSBoundParameters[$name]) }
}
if ($Env) { $list += @('-Env', ($Env -join ',')) }
if ($Stop) { $list += '-Stop' }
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
& "$root/engine/forward.ps1" pipeline @list
exit $LASTEXITCODE
