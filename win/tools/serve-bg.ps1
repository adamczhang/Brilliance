#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: start radiance in a console of its own, logging to a file, for a test or a measurement.
.DESCRIPTION
  The server gets its own (hidden) console so that win\tools\stop-server.ps1 can stop it with
  Ctrl-Break, which the engine takes as SIGTERM: it drains, frees its pools and exits. A process
  holding a GPU is never force-killed (a killed one took the driver down under Brilliance 0.2.2).
  The log ends with "radiance exit status N".
  Prints the server's process id. HIP_VISIBLE_DEVICES, RADIANCE_HOME and the rest come from the
  caller's environment, or -Devices / -RadianceHome.
  -Ppc (or process-per-card in the profile, or its default, auto) starts a process-per-card job: the process
  id printed is its supervisor's, rank 0 logs to -Log and rank r to <Log without .log>.rank<r>.log,
  and stop-server.ps1 with that id stops the whole job.
  For compatibility with earlier launchers, a '!' or '%' in the -Bin, -Config or -Log path is
  refused before the start. The Desktop recognizes this message:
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
$list = @('-Bin', $Bin, '-Config', $Config, '-Log', $Log)
if ($Devices) { $list += @('-Devices', $Devices) }
if ($RadianceHome) { $list += @('-RadianceHome', $RadianceHome) }
if ($Append) { $list += '-Append' }
if ($Ppc) { $list += '-Ppc' }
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
& "$root/engine/forward.ps1" background @list
exit $LASTEXITCODE
