#Requires -Version 5.1
[CmdletBinding()]
param(
  [int]$Port = 8338,
  [int]$EnginePort = 18338,
  [int]$Observe,
  [string]$Engine,
  [string]$Upi,
  [string[]]$ModelDir = @(),
  [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$package = $PSScriptRoot
if ((Split-Path -Leaf $PSScriptRoot) -eq 'tools') {
  $package = Split-Path -Parent $PSScriptRoot
}
foreach ($version in 'current','current.old') {
  if (Test-Path -LiteralPath "$package\$version\dashboard\dashboard.py" -PathType Leaf) {
    $package = Join-Path $package $version
    break
  }
}
$python = Join-Path $package 'runtime\python\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
  if (-not (Test-Path -LiteralPath "$package\cmake\RadWindows.cmake") -or
      (Test-Path -LiteralPath "$package\MANIFEST.json")) {
    throw 'Brilliance needs its bundled Python. Run Updater.exe -Recovery -Repair.'
  }
  $python = Join-Path $package '..\.toolchain\python\python.exe'
  if (-not (Test-Path -LiteralPath $python)) { $python = (Get-Command python.exe -CommandType Application -ErrorAction Stop).Source }
}

$argsForDashboard = @('-B', (Join-Path $package 'dashboard\dashboard.py'), '--port', "$Port")
if ($Observe) { $argsForDashboard += @('--observe', "$Observe") }
else { $argsForDashboard += @('--engine-port', "$EnginePort") }
if ($Engine) { $argsForDashboard += @('--exe', $Engine) }
if ($Upi) { $argsForDashboard += @('--upi', $Upi) }
foreach ($folder in $ModelDir) { $argsForDashboard += @('--model-dir', $folder) }
if (-not $NoBrowser) { $argsForDashboard += '--open' }
& $python -E -s @argsForDashboard
exit $LASTEXITCODE
