#Requires -Version 5.1
<#
.SYNOPSIS
  Internal stage-only Desktop build: prepare a runnable Desktop folder with no inference engine or ZIP.

.DESCRIPTION
  Uses win/app/stage-desktop.ps1 -Standalone to stage Desktop with private Python and microPi,
  then runs the shared package audit on the staged folder. Select a separate local Full or
  Server installation in Desktop to run models.

  Pass -Toolchain, -WebView2Sdk, -UpiExe and -UpiLicense when the pinned local inputs
  are outside their default locations. -UpiLicense defaults beside -UpiExe.
  Use -DeveloperInputs for a local stage with discovered CRT and an unverified SDK.
#>
[CmdletBinding()]
param(
  [string]$OutDir = '',
  [string]$StageDir = '',
  [string]$Toolchain = '',
  [switch]$DeveloperInputs,
  [string]$WebView2Sdk = '',
  [string]$UpiExe = '',
  [string]$UpiLicense = ''
)

$ErrorActionPreference = 'Stop'
$win = Split-Path -Parent $PSScriptRoot
$repo = Split-Path -Parent $win
if (-not $Toolchain) { $Toolchain = Join-Path $repo '.toolchain\toolchain.json' }
if (-not $WebView2Sdk) { $WebView2Sdk = Join-Path $repo '.toolchain\webview2' }
if (-not $UpiExe) { $UpiExe = Join-Path $repo '.toolchain\upi\upi.exe' }
if (-not $OutDir) { $OutDir = Join-Path $repo 'dist\desktop-stage' }
$OutDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutDir)
if (-not $StageDir) { $StageDir = Join-Path $OutDir 'stage' }
$StageDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($StageDir)
$desktopBuild = Join-Path $OutDir 'dashboard-app'

$desktopStage = & (Join-Path $PSScriptRoot 'stage-desktop.ps1') `
  -StageDir $StageDir -DesktopBuildDir $desktopBuild -Toolchain $Toolchain `
  -WebView2Sdk $WebView2Sdk -UpiExe $UpiExe -UpiLicense $UpiLicense -Standalone -DeveloperInputs:$DeveloperInputs
if (-not $?) { throw 'win/app/stage-desktop.ps1 failed' }

# The staged private Python runs the same stdlib audit the full package uses.
& (Join-Path $StageDir 'runtime\python\python.exe') -I -B (Join-Path $win 'tools\package_audit.py') --desktop-only $StageDir | Out-Host
if ($LASTEXITCODE -ne 0) { throw "package_audit.py failed on $StageDir (exit $LASTEXITCODE)" }

Write-Host "== stage-only Desktop: $StageDir"
Write-Host '== entrypoint: "Brilliance Desktop.exe" in that folder (standalone)'
return [ordered]@{
  developerInputs = [bool]$DeveloperInputs
  stageDir        = $StageDir
  desktopBuildDir = $desktopStage.desktopBuildDir
}
