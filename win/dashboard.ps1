#Requires -Version 5.1
[CmdletBinding()]
param(
  [int]$Port = 8338,
  [int]$EnginePort = 18338,
  [int]$Observe,
  [string]$Engine,
  [string]$Goose,
  [string[]]$ModelDir = @(),
  [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$package = $PSScriptRoot
if ((Split-Path -Leaf $PSScriptRoot) -eq 'tools') {
  $package = Split-Path -Parent $PSScriptRoot
  # After an update, root\tools is a junction to current\tools.
  $current = Join-Path $package 'current'
  if (Test-Path -LiteralPath (Join-Path $current 'dashboard\dashboard.py') -PathType Leaf) { $package = $current }
}
$bundledPython = Join-Path $package 'runtime\python\python.exe'
$python = Get-Command $bundledPython -ErrorAction SilentlyContinue
$pythonFlags, $fallbackFlags = @('-E', '-s'), @('-3')
if (-not $python) {
  $python = Get-Command py.exe -ErrorAction SilentlyContinue
  $pythonFlags = $fallbackFlags
}
if (-not $python) {
  $python = Get-Command python.exe -ErrorAction SilentlyContinue
  $pythonFlags = @()
}
if (-not $python) { throw 'Install Python 3.10 or newer to run Brilliance Dashboard.' }
& $python.Source @pythonFlags -c "import sys; sys.exit(sys.version_info < (3, 10))"
if ($LASTEXITCODE -ne 0) { throw 'Install Python 3.10 or newer to run Brilliance Dashboard.' }

$argsForDashboard = @('-B', (Join-Path $package 'dashboard\dashboard.py'), '--port', "$Port")
if ($Observe) { $argsForDashboard += @('--observe', "$Observe") }
else { $argsForDashboard += @('--engine-port', "$EnginePort") }
if ($Engine) { $argsForDashboard += @('--exe', $Engine) }
if ($Goose) { $argsForDashboard += @('--goose', $Goose) }
foreach ($folder in $ModelDir) { $argsForDashboard += @('--model-dir', $folder) }
if (-not $NoBrowser) { $argsForDashboard += '--open' }
& $python.Source @pythonFlags @argsForDashboard
exit $LASTEXITCODE
