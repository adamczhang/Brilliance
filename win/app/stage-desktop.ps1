#Requires -Version 5.1
<#
.SYNOPSIS
  Shared Desktop staging routine for Full (win/package.ps1) and the internal
  stage-only Desktop build (win/app/package-desktop.ps1).

.DESCRIPTION
  Validates the pinned local inputs, builds the native Desktop host from this checkout with
  win/app/build.ps1, and stages the Desktop host, microPi, Dashboard and notices in -StageDir.
  Full supplies the shared Python and VC++ runtimes and packages optional tools separately.
  -Standalone supplies its own lean runtimes, release documents and licences. It connects to a
  separate local installation for inference.
#>
[CmdletBinding()]
param(
  [Parameter(Mandatory)][string]$StageDir,
  [Parameter(Mandatory)][string]$DesktopBuildDir,
  [Parameter(Mandatory)][string]$Toolchain,
  [Parameter(Mandatory)][string]$WebView2Sdk,
  [Parameter(Mandatory)][string]$UpiExe,
  [string]$UpiLicense = '',
  [switch]$DeveloperInputs,
  [switch]$Standalone
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$win = Split-Path -Parent $PSScriptRoot
$repo = Split-Path -Parent $win

function Resolve-LocalInput([string]$path, [string]$label) {
  if (-not $path) { throw "$label is required" }
  if (-not (Test-Path -LiteralPath $path)) { throw "$label not found: $path" }
  return (Resolve-Path -LiteralPath $path).ProviderPath
}
function Assert-LocalFile([string]$path, [string]$label) {
  if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "$label not found: $path" }
}
function New-StageDir([string]$path) {
  return New-Item -ItemType Directory -Force -Path $path
}
function Get-CrtRedistDir([object]$tool) {
  if ($env:VCToolsRedistDir) {
    $dir = Get-ChildItem -LiteralPath (Join-Path $env:VCToolsRedistDir 'x64') -Directory -Filter 'Microsoft.VC*.CRT' -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($dir) { return $dir.FullName }
  }
  # The stage-only build must not depend on VCToolsRedistDir having been set by the caller.
  if ($tool.vcvars) {
    $vs = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $tool.vcvars)))
    $redistRoot = Join-Path $vs 'VC\Redist\MSVC'
    if (Test-Path -LiteralPath $redistRoot) {
      $dir = Get-ChildItem -LiteralPath $redistRoot -Directory | Sort-Object Name -Descending |
        ForEach-Object {
          Get-ChildItem -LiteralPath (Join-Path $_.FullName 'x64') -Directory -Filter 'Microsoft.VC*.CRT' -ErrorAction SilentlyContinue
        } | Select-Object -First 1
      if ($dir) { return $dir.FullName }
    }
  }
  throw 'the VC++ runtime DLLs (Microsoft.VC*.CRT) were not found under VCToolsRedistDir or the toolchain VS root'
}

. (Join-Path $win 'package-inputs.ps1')
if (!$DeveloperInputs) { $pins = Read-ReleaseLock }
$Toolchain = Resolve-LocalInput $Toolchain 'toolchain.json'
$WebView2Sdk = Resolve-LocalInput $WebView2Sdk 'WebView2 SDK'
Assert-LocalFile $UpiExe 'microPi executable'
if (-not $UpiLicense) { $UpiLicense = Join-Path (Get-Item -LiteralPath $UpiExe).DirectoryName 'LICENSE.txt' }
Assert-LocalFile $UpiLicense 'microPi licence'
$upi = [ordered]@{
  version = '0.5.15'
  sha256 = '29703ea7c6e9cf570139bdeed86a52533e9e6d96de15bf40962782a21c960409'
}
function Assert-UpiFiles([string]$exe, [string]$license) {
  $licenseSha = 'dfa1c5de9de5ea19a0eba4f2464dc27c22cb36715ad9f380d4b7e46a267e34d5'
  if ((Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash -ne $upi.sha256) {
    throw "$exe is not the pinned microPi $($upi.version) executable ($($upi.sha256))"
  }
  if ((Get-FileHash -LiteralPath $license -Algorithm SHA256).Hash -ne $licenseSha) {
    throw "$license is not the pinned microPi $($upi.version) licence ($licenseSha)"
  }
}
Assert-UpiFiles $UpiExe $UpiLicense
$StageDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($StageDir)
$DesktopBuildDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($DesktopBuildDir)
if ($Standalone) {
  # Keep compiler scratch and unselected build outputs outside the standalone payload.
  $buildPath = $DesktopBuildDir.TrimEnd('\') + '\'
  if ($buildPath.StartsWith($StageDir.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Choose a Desktop build directory outside the standalone StageDir.'
  }
  if (Test-Path -LiteralPath $StageDir) {
    if (Get-ChildItem -LiteralPath $StageDir -Force | Select-Object -First 1) {
      throw "Choose an empty directory for the standalone stage. Files already exist in $StageDir"
    }
  }
}
New-StageDir $StageDir | Out-Null
if (!$DeveloperInputs) {
  $null = Get-DirectInputPath $StageDir
  New-StageDir $DesktopBuildDir | Out-Null
  $null = Get-DirectInputPath $DesktopBuildDir
}

$webview2SdkVersion = '1.0.2903.40'
foreach ($sdkFile in 'LICENSE.txt', 'NOTICE.txt', 'build\native\include\WebView2.h',
                     'build\native\x64\WebView2Loader.dll') {
  Assert-LocalFile (Join-Path $WebView2Sdk $sdkFile) "WebView2 $webview2Sdk SDK's $sdkFile"
}
if (-not $Standalone) {
  Assert-LocalFile (Join-Path $StageDir 'runtime\python\python.exe') 'shared Python runtime (stage-python.ps1 -Server)'
}

$handles = [Collections.Generic.List[IO.Stream]]::new()
# The standalone Python stage also rereads toolchain.json. Hold the checked
# inputs until that stage and both WebView2 notice copies have completed.
try {
  if (!$DeveloperInputs) {
    $handles.Add([IO.File]::Open($Toolchain, 'Open', 'Read', 'Read'))
    $tool = [IO.File]::ReadAllText($Toolchain) | ConvertFrom-Json
    $crtDir = Resolve-ReleaseCrt $tool $pins
    Assert-ReleaseSdk $WebView2Sdk $pins $handles
    # webview.cpp uses a quoted include, so the source directory wins over /imsvc.
    if (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'WebView2.h')) { throw 'Local header shadows WebView2 SDK' }
  }
Write-Host '== Desktop: building native host (win/app/build.ps1)'
try {
  & (Join-Path $PSScriptRoot 'build.ps1') -Toolchain $Toolchain -WebView2Sdk $WebView2Sdk -OutDir $DesktopBuildDir | Out-Host
} catch {
  throw "win/app/build.ps1 failed: $_"
}
foreach ($built in 'Brilliance Desktop.exe', 'bin\BrillianceDashboard.exe',
                   'bin\WebView2Loader.dll') {
  Assert-LocalFile (Join-Path $DesktopBuildDir $built) "native host's $built"
}

$bin = Join-Path $StageDir 'bin'
New-StageDir $bin | Out-Null
Copy-Item -LiteralPath (Join-Path $DesktopBuildDir 'Brilliance Desktop.exe') -Destination $StageDir
Copy-Item -LiteralPath (Join-Path $DesktopBuildDir 'bin\BrillianceDashboard.exe'),
                       (Join-Path $DesktopBuildDir 'bin\WebView2Loader.dll') -Destination $bin

if ($Standalone) {
  # Full already has the CRT in bin\.
  if ($DeveloperInputs) {
    $tool = Get-Content -LiteralPath $Toolchain -Raw -Encoding UTF8 | ConvertFrom-Json
    $crtDir = Get-CrtRedistDir $tool
  }
  $desktopDlls = 'msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll'
  foreach ($dll in $desktopDlls) {
    Assert-LocalFile (Join-Path $crtDir $dll) "VC++ CRT's $dll"
    if ($DeveloperInputs) { Copy-Item -LiteralPath (Join-Path $crtDir $dll) -Destination $bin }
    else { Copy-PinnedFile (Join-Path $crtDir $dll) (Join-Path $bin $dll) $pins.dlls.$dll }
  }
  & (Join-Path $PSScriptRoot 'stage-python.ps1') -Server -Standalone -StageDir $StageDir -Toolchain $Toolchain | Out-Null
  if (-not $?) { throw 'win/app/stage-python.ps1 failed' }
}

$thirdParty = Join-Path $StageDir 'share\doc\radiance\third_party'
New-StageDir $thirdParty | Out-Null
# These two rules are also in win/package.ps1, where win/tools/gate_checks/runtime_licences.py reads them.
Copy-Item -LiteralPath (Join-Path $WebView2Sdk 'LICENSE.txt') -Destination (Join-Path $thirdParty 'WebView2.LICENSE.txt')
Copy-Item -LiteralPath (Join-Path $WebView2Sdk 'NOTICE.txt') -Destination (Join-Path $thirdParty 'WebView2.NOTICE.txt')
} finally {
  foreach ($handle in $handles) { $handle.Dispose() }
}

$upiDir = Join-Path $StageDir 'tools\upi'
New-StageDir $upiDir | Out-Null
$stagedUpi = Join-Path $upiDir 'upi.exe'
$stagedLicense = Join-Path $upiDir 'LICENSE.txt'
Copy-Item -LiteralPath $UpiExe -Destination $stagedUpi
Copy-Item -LiteralPath $UpiLicense -Destination $stagedLicense
Assert-UpiFiles $stagedUpi $stagedLicense
New-StageDir (Join-Path $StageDir 'user') | Out-Null

Write-Host '== Desktop: staging Dashboard'
Copy-Item -LiteralPath (Join-Path $win 'dashboard.ps1') -Destination (Join-Path $StageDir 'tools\dashboard.ps1')
$dashboardDir = Join-Path $StageDir 'dashboard'
New-StageDir $dashboardDir | Out-Null
# win/tests/dashboard_package_files_test.py reads this list to cover every Dashboard import and asset.
foreach ($file in ('dashboard.py', 'model_plugins.py', 'ktq_packs.py', 'catalog.py', 'repo_aliases.py',
                  'model_scan.py', 'profile_fit.py', 'verified_models.py', 'upi_chat.py', 'attachments.py',
                  'user_data.py', 'desktop_engine.py', 'load_failures.py',
                  'benchmarks.py', 'benchmark_runner.py', 'benchmark_cli.py', 'index.html',
                  'dashboard.css', 'dashboard.js', 'chat.js', 'chat.css', 'desktop_engine.js',
                  'benchmarks.js', 'markdown.js', 'glossary.js')) {
  Assert-LocalFile (Join-Path $win "dashboard\$file") "dashboard\$file"
  Copy-Item -LiteralPath (Join-Path $win "dashboard\$file") -Destination $dashboardDir
}

if ($Standalone) {
  # Verified models come from the selected engine installation.
  # The stage-only Desktop folder has no install generator around it: give it the release
  # documents, licence texts and plugin inventory the shared audit expects, so it can be
  # verified and run on its own while selecting a different local install.
  Write-Host '== Desktop: staging release documents for the stage-only payload'
  $docs = New-StageDir (Join-Path $StageDir 'docs')
  foreach ($doc in 'DASHBOARD.md', 'AGENT-INSTRUCTIONS.md', 'SERVER.md', 'PREVIEW.md', 'PERFORMANCE.md',
                   'SERVICE.md', 'SUPPORT.md', 'TROUBLESHOOTING.md', 'TERMS-OF-USE.md') {
    Copy-Item -LiteralPath (Join-Path $win $doc) -Destination $docs.FullName
  }
  foreach ($doc in 'REFERENCE.md', 'docs\NEMOCHONK.md', 'docs\LOOP.md',
                   'docs\HC-CASCADE.md') {
    Copy-Item -LiteralPath (Join-Path $repo $doc) -Destination $docs.FullName
  }
  Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'README-desktop.txt') -Destination (Join-Path $StageDir 'README.txt')
  $shareDoc = Join-Path $StageDir 'share\doc\radiance'
  New-StageDir $shareDoc | Out-Null
  Copy-Item -LiteralPath (Join-Path $repo 'LICENSE') -Destination (Join-Path $shareDoc 'LICENSE')
  Copy-Item -LiteralPath (Join-Path $repo 'NOTICE') -Destination (Join-Path $shareDoc 'NOTICE')
  # Mirrors cmake's install(DIRECTORY win/licenses/ DESTINATION share/doc/radiance/third_party).
  Get-ChildItem -LiteralPath (Join-Path $win 'licenses') -File | Copy-Item -Destination $thirdParty
  Copy-Item -Recurse -LiteralPath (Join-Path $win 'model-licenses') -Destination $shareDoc
  New-StageDir (Join-Path $StageDir 'profiles') | Out-Null
  Copy-Item -LiteralPath (Join-Path $win 'profiles\DeepSeek-1214-NOTICE.txt') -Destination (Join-Path $StageDir 'profiles')
  $libexec = Join-Path $StageDir 'libexec\brilliance'
  New-StageDir $libexec | Out-Null
  # Full and Server receive this file together with profiles/catalog.json from model_catalog.py.
  Assert-LocalFile (Join-Path $win 'libexec\model-catalog.json') 'libexec\model-catalog.json'
  Copy-Item -LiteralPath (Join-Path $win 'libexec\model-catalog.json') -Destination $libexec
  Copy-Item -LiteralPath (Join-Path $win 'libexec\native-local.yaml') -Destination $libexec
  Copy-Item -LiteralPath (Join-Path $win 'cmake\package.tsv') -Destination $libexec
  foreach ($required in 'user', 'engine\activation.py', 'libexec\brilliance\package.tsv',
                       'libexec\brilliance\native-local.yaml', 'libexec\brilliance\model-catalog.json') {
    if (-not (Test-Path -LiteralPath (Join-Path $StageDir $required))) {
      throw "stage-only Desktop is missing $required"
    }
  }
}

if (!$DeveloperInputs) {
  Assert-ReleaseSdk $WebView2Sdk $pins
  Assert-StagedSdk $StageDir $pins
  if ($Standalone) { Assert-StagedCrt $StageDir $pins -Standalone }
}

return [ordered]@{
  developerInputs = [bool]$DeveloperInputs
  desktopBuildDir = $DesktopBuildDir
  upi = $upi
}
