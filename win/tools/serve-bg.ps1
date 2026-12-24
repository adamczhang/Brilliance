#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: start radiance in a console of its own, logging to a file, for a test or a measurement.
.DESCRIPTION
  The server gets its own (minimised) console so that win\tools\stop-server.ps1 can stop it with
  Ctrl-Break, which the engine takes as SIGTERM: it drains, frees its pools and exits. A process
  holding a GPU is never force-killed (a killed one took the driver down under Brilliance 0.2.2).
  The log ends with "radiance exit status N".
  Prints the server's process id. HIP_VISIBLE_DEVICES, RADIANCE_HOME and the rest come from the
  caller's environment, or -Devices / -RadianceHome.
  -Ppc (or process-per-card in the profile, or its default, auto) starts a process-per-card job: the process
  id printed is its supervisor's, rank 0 logs to -Log and rank r to <Log without .log>.rank<r>.log,
  and stop-server.ps1 with that id stops the whole job.
  Paths: the command runs under cmd /v:on (below), so a '!' or a '%name%' in the -Bin, -Config or -Log
  path is expanded by cmd and the server would not start. Such a path is refused before the start:
  exit 2 with "serve-bg: stopped: Brilliance can't start from a folder whose path contains ! or %".
.EXAMPLE
  powershell -File tools\serve-bg.ps1 -Bin bin -Config profiles\qwen27-preview.yaml -Log logs\serve.log -Devices 2
#>
param(
  [Parameter(Mandatory)][string]$Bin,
  [Parameter(Mandatory)][string]$Config,
  [Parameter(Mandatory)][string]$Log,
  [string]$Devices = '',
  [string]$RadianceHome = '',
  # Add to the log rather than start it afresh (serve.ps1 writes its own lines at its head first).
  [switch]$Append,
  # One process a card under a supervisor (BRILLIANCE_PPC=1; core/ppc/supervise.h).
  [switch]$Ppc
)
$ErrorActionPreference = 'Stop'
$Bin = (Resolve-Path $Bin).Path
$Config = (Resolve-Path $Config).Path
# The log's full path first, against this PowerShell's location (a bare `srv.log` has no parent of
# its own, and New-Item refuses the empty one), then its folder.
$Log = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Log)
# cmd /v:on (below) would expand a '!' or '%' in these paths, and the server would not start: refuse
# before anything runs, in words the Desktop's load-failure reader maps (load_failures.py, "path").
foreach ($path in @($Bin, $Config, $Log)) {
  if ($path.IndexOfAny([char[]]'!%') -ge 0) {
    Write-Host "serve-bg: stopped: Brilliance can't start from a folder whose path contains ! or %: $path. Move or rename the folder."
    exit 2
  }
}
New-Item -ItemType Directory -Force ([IO.Path]::GetDirectoryName($Log)) | Out-Null
# Without -RadianceHome the engine finds its plugin home beside itself: share\radiance in a
# package, radiance_home in a build tree.
if ($RadianceHome) { $env:RADIANCE_HOME = $RadianceHome }
if ($Devices) { $env:HIP_VISIBLE_DEVICES = $Devices }
if ($Ppc) { $env:BRILLIANCE_PPC = '1' }
# cmd owns the new console and the redirection; radiance shares that console, so the Ctrl-Break
# stop-server.ps1 sends to it reaches the engine. cmd appends radiance's exit status to the log
# (delayed expansion, /v:on: %errorlevel% would be read before radiance ran). The console window is
# hidden (since 2026-11-18: no windows on the desktop); the console still exists, so the
# Ctrl-Break that stop-server.ps1 sends through AttachConsole still reaches the engine. Closing a
# visible server console had ended a hung test server once (why-prod-hwq2-1).
$redir = if ($Append) { '>>' } else { '>' }
$cmd = "`"`"$Bin\radiance.exe`" --config `"$Config`" $redir `"$Log`" 2>&1 & echo radiance exit status !errorlevel! >> `"$Log`"`""
$p = Start-Process -FilePath "$env:SystemRoot\System32\cmd.exe" -ArgumentList '/v:on', '/c', $cmd -WindowStyle Hidden -PassThru
# The engine is cmd's child; wait until it exists and report its id.
for ($i = 0; $i -lt 100; $i++) {
  $child = Get-CimInstance Win32_Process -Filter "ParentProcessId=$($p.Id) AND Name='radiance.exe'" -ErrorAction SilentlyContinue
  if ($child) { break }
  Start-Sleep -Milliseconds 100
}
if (-not $child) { throw "radiance did not start (see $Log)" }
$child.ProcessId
