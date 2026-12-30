#Requires -Version 5.1
# Shared pinned compiler environment for native Windows launchers. Dot-source
# from a launcher's build script before entering its private scratch directory.
param(
  [Parameter(Mandatory)][string]$SourceDir,
  [Parameter(Mandatory)][string]$OutDir,
  [Parameter(Mandatory)][string]$Toolchain
)

$tool = [IO.File]::ReadAllText((Resolve-Path -LiteralPath $Toolchain).Path) | ConvertFrom-Json
$clang = Join-Path (Split-Path -Parent $tool.clang) 'clang-cl.exe'
if (-not (Test-Path -LiteralPath $clang -PathType Leaf)) { throw "Missing clang-cl: $clang" }
$out = [IO.Directory]::CreateDirectory([IO.Path]::GetFullPath($OutDir)).FullName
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

function Invoke-LauncherBuild([string]$Output, [string[]]$Sources, [string[]]$Options,
                              [string[]]$Libraries, [string]$Subsystem, [string]$Manifest) {
  $files = @($Sources | ForEach-Object { Join-Path $SourceDir $_ })
  $linkerFlags = @("/SUBSYSTEM:$Subsystem")
  if ($Manifest) { $linkerFlags += '/MANIFEST:NO' }
  & $clang @compilerFlags @Options @files "/Fe$Output" '/link' @linkerFlags @Libraries
  if ($LASTEXITCODE -ne 0) { throw "Building $Output failed (exit $LASTEXITCODE)" }
  if ($Manifest) {
    & mt.exe -nologo -manifest (Join-Path $SourceDir $Manifest) "-outputresource:$Output;#1"
    if ($LASTEXITCODE -ne 0) { throw "Embedding $Manifest failed (exit $LASTEXITCODE)" }
  }
}
