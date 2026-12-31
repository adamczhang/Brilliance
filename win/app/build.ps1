#Requires -Version 5.1
param(
  [Parameter(Mandatory)][string]$OutDir,
  [Parameter(Mandatory)][string]$Toolchain,
  [string]$WebView2Sdk,
  [switch]$TestHooks,
  [switch]$WithoutWebView2
)
$ErrorActionPreference = 'Stop'
if ($WithoutWebView2 -and -not $TestHooks) {
  throw 'The SDK-free build is for launcher tests only.'
}
if (-not $WithoutWebView2 -and -not $WebView2Sdk) {
  throw 'Pass -WebView2Sdk with the extracted Microsoft.Web.WebView2 NuGet package.'
}
. (Join-Path $PSScriptRoot '..\launcher-build.ps1') -SourceDir $PSScriptRoot -OutDir $OutDir -Toolchain $Toolchain
$bin = [IO.Directory]::CreateDirectory((Join-Path $out 'bin')).FullName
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

Push-Location -LiteralPath $scratch
try {
  $base = @('user32.lib', 'shell32.lib')
  Push-Location -LiteralPath $SourceDir
  try {
    & rc.exe /nologo /fo $desktopIcon desktop.rc
    if ($LASTEXITCODE -ne 0) { throw "Compiling the desktop icon failed (exit $LASTEXITCODE)" }
  } finally { Pop-Location }
  Invoke-LauncherBuild (Join-Path $out 'Brilliance Desktop.exe') @('bootstrap.cpp', 'common.cpp') @($desktopIcon) $base 'WINDOWS' 'desktop.manifest'
  Invoke-LauncherBuild (Join-Path $bin 'BrillianceDashboard.exe') @('host.cpp', 'common.cpp', 'companion.cpp', 'webview.cpp') ($hostFlags + $desktopIcon) ($base + @('ole32.lib', 'gdi32.lib', 'advapi32.lib', 'bcrypt.lib')) 'WINDOWS' 'desktop.manifest'
  if (-not $WithoutWebView2) { Copy-Item -LiteralPath $loader -Destination $bin -Force }
  if ($TestHooks) {
    Invoke-LauncherBuild (Join-Path $scratch 'paths.exe') @('tests/paths.cpp', 'common.cpp') @() $base 'CONSOLE'
    if (-not $WithoutWebView2) {
      Invoke-LauncherBuild (Join-Path $scratch 'probe-loader.dll') @('tests/webview2_loader.cpp') @('/LD') @('ole32.lib') 'WINDOWS'
    }
  }
}
finally {
  Pop-Location
}
Write-Output "RESULT launcher-build pass $out"
