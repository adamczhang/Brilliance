#Requires -Version 5.1
param(
  [Parameter(Mandatory)][string]$OutDir,
  [Parameter(Mandatory)][string]$Toolchain,
  [string]$WebView2Sdk,
  [switch]$TestHooks,
  [switch]$WithoutWebView2
)
$ErrorActionPreference = 'Stop'
$source = $PSScriptRoot
if ($WithoutWebView2 -and -not $TestHooks) {
  throw 'The SDK-free build is for launcher tests only.'
}
if (-not $WithoutWebView2 -and -not $WebView2Sdk) {
  throw 'Pass -WebView2Sdk with the extracted Microsoft.Web.WebView2 NuGet package.'
}
$tool = [IO.File]::ReadAllText((Resolve-Path -LiteralPath $Toolchain).Path) | ConvertFrom-Json
$clang = Join-Path (Split-Path -Parent $tool.clang) 'clang-cl.exe'
if (-not (Test-Path -LiteralPath $clang -PathType Leaf)) { throw "Missing clang-cl: $clang" }
$out = [IO.Directory]::CreateDirectory([IO.Path]::GetFullPath($OutDir)).FullName
$bin = [IO.Directory]::CreateDirectory((Join-Path $out 'bin')).FullName
$scratch = [IO.Directory]::CreateDirectory((Join-Path $out 'build')).FullName
$env:TEMP = $scratch
$env:TMP = $scratch

# Mirror win/env.ps1's pinned Windows SDK and MSVC setup, with an explicit toolchain
# manifest so this also runs from an isolated worktree without bootstrapping ROCm.
cmd.exe /c $([string]::Format('"{0}" -vcvars_ver={1} >nul 2>&1 && set', $tool.vcvars, $tool.msvc_toolset)) |
  ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2]) }
  }
if ($LASTEXITCODE -ne 0 -or $env:VCToolsVersion -ne $tool.msvc_toolset) {
  throw "vcvars64 did not load MSVC $($tool.msvc_toolset)"
}
$compilerFlags = @('/nologo', '/std:c++20', '/utf-8', '/O2', '/MT', '/EHsc', '/W4', '/WX',
                   '/DUNICODE', '/D_UNICODE', '/D_WIN32_WINNT=0x0A00', '-fuse-ld=lld')
$hostFlags = @()
$desktopIcon = Join-Path $scratch 'desktop.res'
if ($TestHooks) { $hostFlags += '/DD4_TEST_HOOKS' }
if ($WithoutWebView2) {
  $hostFlags += '/DD4_NO_WEBVIEW2'
} else {
  $sdk = (Resolve-Path -LiteralPath $WebView2Sdk).Path
  $header = Join-Path $sdk 'build/native/include'
  $loader = Join-Path $sdk 'build/native/x64/WebView2Loader.dll'
  if (-not (Test-Path -LiteralPath (Join-Path $header 'WebView2.h')) -or
      -not (Test-Path -LiteralPath $loader)) {
    throw 'The WebView2 SDK must contain build/native/include and the x64 loader DLL.'
  }
  $hostFlags += @('/imsvc', $header)
}

function Invoke-LauncherBuild([string]$Output, [string[]]$Sources, [string[]]$Options,
                              [string[]]$Libraries, [string]$Subsystem) {
  $files = @($Sources | ForEach-Object { Join-Path $source $_ })
  $linkerFlags = @("/SUBSYSTEM:$Subsystem")
  if ($Subsystem -eq 'WINDOWS') {
    $linkerFlags += '/MANIFEST:NO'
  }
  & $clang @compilerFlags @Options @files "/Fe$Output" '/link' @linkerFlags @Libraries
  if ($LASTEXITCODE -ne 0) { throw "Building $Output failed (exit $LASTEXITCODE)" }
  if ($Subsystem -eq 'WINDOWS') {
    & mt.exe -nologo -manifest (Join-Path $source 'desktop.manifest') "-outputresource:$Output;#1"
    if ($LASTEXITCODE -ne 0) { throw "Embedding the desktop manifest failed (exit $LASTEXITCODE)" }
  }
}

Push-Location -LiteralPath $scratch
try {
  Push-Location -LiteralPath $source
  try {
    & rc.exe /nologo /fo $desktopIcon desktop.rc
    if ($LASTEXITCODE -ne 0) { throw "Compiling the desktop icon failed (exit $LASTEXITCODE)" }
  } finally { Pop-Location }
  $base = @('user32.lib', 'shell32.lib')
  Invoke-LauncherBuild (Join-Path $bin 'goose.exe') @('goose.cpp', 'common.cpp') @() $base 'CONSOLE'
  Invoke-LauncherBuild (Join-Path $out 'Brilliance Desktop.exe') @('bootstrap.cpp', 'common.cpp') @($desktopIcon) $base 'WINDOWS'
  Invoke-LauncherBuild (Join-Path $bin 'BrillianceDashboard.exe') @('host.cpp', 'common.cpp', 'companion.cpp', 'webview.cpp') ($hostFlags + $desktopIcon) ($base + @('ole32.lib', 'gdi32.lib')) 'WINDOWS'
  if (-not $WithoutWebView2) { Copy-Item -LiteralPath $loader -Destination $bin -Force }
  if ($TestHooks) {
    Invoke-LauncherBuild (Join-Path $scratch 'paths.exe') @('tests/paths.cpp', 'common.cpp') @() $base 'CONSOLE'
  }
}
finally {
  Pop-Location
}
Write-Output "RESULT launcher-build pass $out"
