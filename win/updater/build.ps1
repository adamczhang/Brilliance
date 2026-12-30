#Requires -Version 5.1
param(
  [Parameter(Mandatory)][string]$OutDir,
  [Parameter(Mandatory)][string]$Toolchain
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '..\launcher-build.ps1') -SourceDir $PSScriptRoot -OutDir $OutDir -Toolchain $Toolchain

Push-Location -LiteralPath $scratch
try {
  # Explicit asInvoker prevents Windows installer detection from prompting for elevation.
  Invoke-LauncherBuild (Join-Path $out 'Updater.exe') @('updater.cpp') @() @('user32.lib', 'shell32.lib') 'CONSOLE' 'updater.manifest'
} finally {
  Pop-Location
}
Write-Output "RESULT updater-build pass $out"
