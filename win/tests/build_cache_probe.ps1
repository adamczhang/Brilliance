#Requires -Version 5.1
# Scheduled host-tests (policy), host-build / hip-build. Use a separate PowerShell process.
# -Tool both and sccache need one scheduler port. No device execution or build-tree writes.
[CmdletBinding()]
param(
  [Parameter(Mandatory)][ValidateSet('policy','host','hip')][string]$Flavor,
  [Parameter(Mandatory)][string]$CacheRoot,
  [ValidateSet('ccache','sccache','both')][string]$Tool = 'both'
)
$ErrorActionPreference = 'Stop'
$win = Split-Path -Parent $PSScriptRoot
. (Join-Path $win 'env.ps1')
. (Join-Path $win 'tools\build_cache.ps1')
$repo = Split-Path -Parent $win
$root = Resolve-BuildCacheRoot $repo $CacheRoot
$dir = Join-Path $root ("probe-$Flavor-" + [guid]::NewGuid().ToString('N').Substring(0,8))
[void][IO.Directory]::CreateDirectory($dir)
Write-Host "Build cache probe scratch: $dir"
if ($Flavor -eq 'policy') {
  # Exercise transitions without configuring, deleting or touching a real build tree.
  $ci = "$dir\.toolchain\host-ci"
  $outputs = Join-Path $dir 'artifacts'
  [void][IO.Directory]::CreateDirectory($ci)
  [IO.File]::WriteAllText("$ci\ccache.exe", 'placeholder')
  $default = Start-BuildCache $dir host default
  if ('-UCMAKE_CXX_COMPILER_LAUNCHER' -notin $default.Config) { throw 'Legacy host-ci disabled' }
  foreach ($p in @((Start-BuildCache $dir host off), (Start-BuildCache $dir hip default),
                   (Start-BuildCache $dir host ccache "$outputs\missing"))) {
    if ($p.Active -or '-DRAD_CCACHE_PROGRAM:FILEPATH=' -notin $p.Config) { throw 'Cache fallback failed' }
    foreach ($lang in 'C','CXX','HIP') {
      if ("-DCMAKE_$($lang)_COMPILER_LAUNCHER:STRING=" -notin $p.Config) { throw "Stale $lang launcher" }
    }
  }
  $escaped = $true
  try { [void](Resolve-BuildCacheRoot $dir "$outputs\..\outside") } catch { $escaped = $false }
  if ($escaped) { throw 'Accepted an external cache' }
  $env:CCACHE_BASEDIR = $repo
  $env:CCACHE_SLOPPINESS = 'time_macros'
  $p = Start-BuildCache $repo hip ccache $root
  try {
    if (-not $p.Active -or $env:CCACHE_BASEDIR -or $env:CCACHE_SLOPPINESS) { throw 'Cache isolation failed' }
    if ('-DCMAKE_HIP_COMPILER_LAUNCHER:STRING=' -notin $p.Config) { throw 'Enabled device cache' }
    foreach ($lang in 'C','CXX') {
      $prefix = "-DCMAKE_$($lang)_COMPILER_LAUNCHER:STRING="
      if (-not ($p.Config -like ($prefix + '*ccache.exe;namespace=$<TARGET_PROPERTY:NAME>;*direct_mode=false*'))) {
        throw "Missing $lang launcher"
      }
    }
  } finally { Stop-BuildCache $p }
  if ($env:CCACHE_BASEDIR -ne $repo -or $env:CCACHE_SLOPPINESS -ne 'time_macros') { throw 'Leaked cache settings' }
  Write-Host 'RESULT cache-policy pass'
  exit 0
}
$tools = if ($Tool -eq 'both') { 'ccache','sccache' } else { $Tool }
if ('sccache' -in $tools -and [int]$env:RED_SCHED_PORT -le 0) { throw 'Reserve --ports 1 for sccache' }

# Official x86-64 Windows releases, SHA-256 of the extracted files.
$hashes = @{
  ccache  = '1C9404CF061C3955F79941C30C0CA0A5040F20B5E4BAB57B4BA995C6B2FE7A6E' # 4.14.4
  sccache = 'EFC8BAD318B14A0FEBCC7F37EE7F3885BF12A38E3F79CF73EA1F8469C1DA7199' # 0.23.0
}
foreach ($name in $tools) {
  if ((Get-FileHash -LiteralPath "$root\$name.exe").Hash -ne $hashes[$name]) { throw "Unexpected $name.exe" }
}
Get-ChildItem Env: | Where-Object Name -match '^_?S?CCACHE_' | ForEach-Object { Remove-Item "Env:$($_.Name)" }
$env:TEMP = $env:TMP = $dir
$env:CCACHE_CONFIGPATH = "$dir\ccache.conf"
$env:CCACHE_DIR = "$dir\ccache"
$env:SCCACHE_CONF = "$dir\config.toml"
$env:SCCACHE_CACHED_CONF = "$dir\cached-config.toml"
$env:SCCACHE_DIR = "$dir\sccache"
$env:SCCACHE_CACHE_SIZE = '128M'
$env:SCCACHE_DIRECT = 'false'
$env:SCCACHE_SERVER_PORT = $env:RED_SCHED_PORT
$env:SCCACHE_IDLE_TIMEOUT = '120'
[IO.File]::WriteAllText($env:SCCACHE_CONF, '')
[IO.File]::WriteAllLines($env:CCACHE_CONFIGPATH, @('direct_mode = false','max_size = 128M','compiler_check = content'))
$compiler = Join-Path $env:HIP_CLANG_PATH 'clang++.exe'
$ext = if ($Flavor -eq 'hip') { 'hip' } else { 'cpp' }
$src = "$dir\probe.$ext"
$code = @'
#include <cstdint>
#include "generated.h"
#define SOURCE_ID @SOURCE_ID@
extern "C" const char* probe_path() { return __FILE__; }
extern "C" int probe_host() { return BUILD_ID + FLAG + SOURCE_ID; }
#ifdef __HIP__
#include <hip/hip_runtime.h>
extern "C" __global__ void probe_kernel(int* out) { *out = BUILD_ID + FLAG + SOURCE_ID; }
#endif
'@

function Get-ProbeHash([byte[]]$Bytes) {
  $sha = [Security.Cryptography.SHA256]::Create()
  try { return [BitConverter]::ToString($sha.ComputeHash($Bytes)).Replace('-','') } finally { $sha.Dispose() }
}

if ($Flavor -eq 'hip') {
  # Match RadAddPlugin.cmake: first 16 hex digits of SHA256(target/relative-source).
  $cuid = (Get-ProbeHash ([Text.Encoding]::UTF8.GetBytes('build_cache_probe/probe.hip'))).Substring(0,16).ToLowerInvariant()
  Write-Host "PROBE hip -cuid=$cuid"
  # This single-unit COFF object contains one offload bundle. Reuse the
  # device-code comparator's decoder before hashing the embedded ELF alone.
  $readImage = @'
import hashlib, pathlib, sys
sys.path.insert(0, sys.argv[1])
from devcode_compare import bundles, elf_symbols
images = bundles(pathlib.Path('probe.obj').read_bytes())
if len(images) != 1:
    sys.exit(f'Expected one HIP image, found {len(images)}')
_, target, image = images[0]
if target != 'hip-amdgcn-amd-amdhsa--' + sys.argv[2]:
    sys.exit(f'Unexpected HIP target {target}')
if 'probe_kernel' not in elf_symbols(image):
    sys.exit('Missing probe_kernel in device code')
print(hashlib.sha256(image).hexdigest())
'@
}

function Set-ProbeInput([string]$Path, [string]$Content) {
  if (-not [IO.File]::Exists($Path) -or [IO.File]::ReadAllText($Path) -cne $Content) {
    [IO.File]::WriteAllText($Path, $Content)
  }
}

function Invoke-ProbeCompile([string]$Arm, [string[]]$Launcher, [int]$Id, [int]$SourceId, [int]$Flag, [string]$Chip) {
  Set-ProbeInput "$dir\generated.h" "#define BUILD_ID $Id"
  Set-ProbeInput $src ($code.Replace('@SOURCE_ID@', "$SourceId"))
  foreach ($file in 'probe.obj','probe.d') {
    if (Test-Path -LiteralPath $file) { Remove-Item -LiteralPath $file }
  }
  $flags = @('-O2','-std=gnu++20','-DNDEBUG','-D_DLL','-D_MT','-Xclang','--dependent-lib=msvcrt',
             '-MD','-MT','probe.obj','-MF','probe.d',"-DFLAG=$Flag",'-o','probe.obj','-c',$src)
  if ($Flavor -eq 'hip') {
    $flags += @('-D__HIP_PLATFORM_AMD__=1',"--offload-arch=$Chip","-cuid=$cuid",'-isystem',"$env:HIP_PATH\include")
  } else {
    $flags += @('-g','-Xclang','-gcodeview','-gno-codeview-command-line',
                "-fdebug-prefix-map=$dir=/brilliance/src",'-fdebug-compilation-dir=/brilliance/build')
  }
  $watch = [Diagnostics.Stopwatch]::StartNew()
  if ($Launcher) { & $Launcher[0] $compiler @flags | Out-Host } else { & $compiler @flags | Out-Host }
  if ($LASTEXITCODE) { throw "$Arm compile failed ($LASTEXITCODE)" }
  $watch.Stop()
  $deps = [IO.File]::ReadAllText("$dir\probe.d")
  if (-not $deps.Contains("probe.$ext") -or -not $deps.Contains('generated.h')) { throw "$Arm lost dependencies" }
  $bytes = [IO.File]::ReadAllBytes("$dir\probe.obj")
  $strings = [Text.Encoding]::ASCII.GetString($bytes).Replace('/', '\')
  if (-not $strings.Contains($src)) { throw "$Arm changed __FILE__" }
  # clang's COFF TimeDateStamp varies between invocations. Compare every other byte.
  [Array]::Clear($bytes, 4, 4)
  $hash = Get-ProbeHash $bytes
  $device = ''
  if ($Flavor -eq 'hip') {
    $device = $readImage | & "$repo\.toolchain\python\python.exe" -I -B - "$win\tools" $Chip
    if ($LASTEXITCODE -or -not $device) { throw "$Arm invalid HIP image for $Chip" }
  }
  Write-Host "PROBE $Flavor $Arm id=$Id source=$SourceId flag=$Flag chip=$Chip ms=$($watch.ElapsedMilliseconds) coff=$hash device=$device"
  return [pscustomobject]@{ Coff = $hash; Device = $device }
}

Push-Location $dir
try {
  # Change one input at a time: generated header, source, flag, then HIP target.
  $cases = @(@(1,1,1,'gfx1201'),@(2,1,1,'gfx1201'),@(2,2,1,'gfx1201'),@(2,2,2,'gfx1201'))
  if ($Flavor -eq 'hip') { $cases += ,@(2,2,2,'gfx1200') }
  $baseline = foreach ($case in $cases) {
    $first = Invoke-ProbeCompile 'uncached' @() @case
    $repeat = Invoke-ProbeCompile 'uncached-repeat' @() @case
    if ($repeat.Device -ne $first.Device) { throw "Unstable uncached HIP image for $case" }
    if ($repeat.Coff -ne $first.Coff) { throw "Unstable uncached object for $case" }
    $first
  }
  if (@($baseline.Coff | Sort-Object -Unique).Count -ne $cases.Count) { throw 'Uncached controls did not differ' }
  if ($Flavor -eq 'hip' -and @($baseline.Device | Sort-Object -Unique).Count -ne $cases.Count) {
    throw 'Uncached HIP images did not differ'
  }
  Write-Host "RESULT $Flavor-uncached pass"
  $failed = @()
  foreach ($name in $tools) {
    $exe = "$root\$name.exe"
    $started = $false
    try {
      & $exe --version
      if ($LASTEXITCODE) { throw "$name version failed" }
      if ($name -eq 'sccache') {
        & $exe --start-server
        if ($LASTEXITCODE) { throw 'Could not start private sccache server' }
        $started = $true
      }
      for ($i = 0; $i -lt $cases.Count; $i++) {
        $case = $cases[$i]
        foreach ($pass in 'cold','hot') {
          $actual = Invoke-ProbeCompile "$name-$pass" @($exe) @case
          if ($actual.Device -ne $baseline[$i].Device) { throw "$name $pass HIP image differs from uncached case $i" }
          if ($actual.Coff -ne $baseline[$i].Coff) { throw "$name $pass object differs from uncached case $i" }
        }
      }
      # Identical objects alone can also mean the launcher always bypassed its cache.
      $stats = if ($name -eq 'ccache') { & $exe --print-stats } else { & $exe --show-stats }
      if ($LASTEXITCODE -or
          -not ($stats -match "^\s*(preprocessed_cache_hit|Cache hits)\s+$($cases.Count)\s*$") -or
          -not ($stats -match "^\s*(cache_miss|Cache misses)\s+$($cases.Count)\s*$")) {
        throw "Expected $($cases.Count) misses and $($cases.Count) hits for $name"
      }
      Write-Host "PROBE $name objects, dependencies and cache hit counts matched."
    } catch {
      $failed += $name
      Write-Warning "$name probe failed: $_"
    } finally {
      if ($name -eq 'ccache' -or $started) {
        & $exe --show-stats
        if ($LASTEXITCODE) { $failed += $name }
      }
      if ($started) {
        & $exe --stop-server
        if ($LASTEXITCODE) { $failed += $name }
      }
      if ($name -in $failed) { Write-Host "RESULT $Flavor-$name fail" }
      else { Write-Host "RESULT $Flavor-$name pass" }
    }
  }
  if ($failed) { throw "Probe failures: $failed" }
} finally { Pop-Location }
