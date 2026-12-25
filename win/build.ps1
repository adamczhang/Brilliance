#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: configure and build in a build shell, and optionally run the test gate.

.DESCRIPTION
  Makes this process a build shell (win\env.ps1), then configures build-win\<flavor> with Ninja and
  the project's toolchain file and builds it.

    host  RAD_WITH_HIP=OFF: the host backend, every tool, plugin and test that needs no card (M1)
    hip   RAD_WITH_HIP=ON for the pinned GPU target (M2)

  Optional host CI settings in the local .toolchain\host-ci directory:
    no-symbols    Create this empty file to skip CodeView and PDBs at the usual -O2.
    ccache.exe    Place ccache here to cache C and C++ objects in host-ci\cache.
  Remove either file and run this script again to disable that setting.

.PARAMETER Flavor
  host (default) or hip.
.PARAMETER Test
  Run ctest afterwards (-j from -Jobs), output on failure.
.PARAMETER Jobs
  Parallel jobs for the build and the tests (default: the logical processor count).
.PARAMETER Reconfigure
  Delete the CMake cache first.
.PARAMETER Target
  Build only these targets.
.PARAMETER KeepGoing
  Keep building past failures (ninja -k 0), to collect every error in one pass.
.PARAMETER GpuTargets
  hip only: build device code for these targets instead of the toolchain's (win\setup.ps1
  -GpuTarget), for example -GpuTargets gfx1201 for a faster one-chip developer build. A list may be
  comma or semicolon separated. A package (win\package.ps1) needs the toolchain's full list.
#>
[CmdletBinding()]
param(
  [ValidateSet('host', 'hip')][string]$Flavor = 'host',
  [switch]$Test,
  [int]$Jobs = [Environment]::ProcessorCount,
  [switch]$Reconfigure,
  [string[]]$Target,
  [switch]$KeepGoing,
  [string[]]$GpuTargets,
  [switch]$VopdOn,
  [string]$HostArch = '',
  [ValidateSet('RelWithDebInfo', 'Release')][string]$BuildType = 'RelWithDebInfo'
)
$ErrorActionPreference = 'Continue'
$repo = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot 'env.ps1')

$build = Join-Path $repo "build-win\$Flavor"
if ($Reconfigure -and (Test-Path (Join-Path $build 'CMakeCache.txt'))) { Remove-Item -Force (Join-Path $build 'CMakeCache.txt') }
$hip = $(if ($Flavor -eq 'hip') { 'ON' } else { 'OFF' })
$cfg = @('-S', $repo, '-B', $build, '-G', 'Ninja',
         "-DCMAKE_TOOLCHAIN_FILE=$repo\win\cmake\windows-rocm.cmake",
         "-DCMAKE_BUILD_TYPE=$BuildType", "-DRAD_WITH_HIP=$hip")
if ($VopdOn) {
  $cfg += '-DRAD_HIP_VOPD_REPEATABLE=ON'
  Write-Host 'RDNA3 VOPD dual-issue enabled (-DRAD_HIP_VOPD_REPEATABLE=ON)' -ForegroundColor Yellow
}
if ($HostArch) {
  $cfg += "-DRAD_HOST_TUNE_ARCH=$HostArch"
  Write-Host "Host CPU tune architecture: $HostArch (-DRAD_HOST_TUNE_ARCH=$HostArch)" -ForegroundColor Yellow
}
if ($GpuTargets) {
  $env:BRILLIANCE_GPU_TARGETS = (@($GpuTargets | ForEach-Object { "$_" -split '[,; ]+' } | Where-Object { $_ }) -join ';')
  Write-Host "GPU targets for this build: $env:BRILLIANCE_GPU_TARGETS (-GpuTargets)" -ForegroundColor Yellow
}
if ($Flavor -eq 'hip') {
  # CMake does not remove DLLs belonging to targets omitted by a later configure.
  # The engine would still discover those kernels when loading the source tree.
  $chips = $env:BRILLIANCE_GPU_TARGETS -split ';'
  $kernels = Join-Path $build 'radiance_home\kernels'
  if (($chips -notcontains 'gfx1100' -and (Test-Path -LiteralPath (Join-Path $kernels 'libr3d.dll'))) -or
      (-not ($chips -match '^gfx12') -and (Test-Path -LiteralPath (Join-Path $kernels 'libr4d.dll')))) {
    throw "Incompatible kernels remain in $kernels. Move the old build-win\hip folder aside before switching GPU families."
  }
  foreach ($key in 'RAD_GPU_TARGETS','GPU_TARGETS','CMAKE_HIP_ARCHITECTURES') {
    $cfg += "-D$key=$env:BRILLIANCE_GPU_TARGETS"
  }
}
& cmake @cfg
if ($LASTEXITCODE -ne 0) { Write-Host 'configure failed' -ForegroundColor Red; exit 1 }

$b = @('--build', $build, '-j', $Jobs)
if ($Target) { $b += @('--target') + $Target }
if ($KeepGoing) { $b += @('--', '-k', '0') }
& cmake @b
if ($LASTEXITCODE -ne 0) { Write-Host 'build failed' -ForegroundColor Red; exit 2 }
# The commit the binaries carry, as one line, so the build log names what it built (the release's
# G1.build gate binds the log to the candidate by it). A build with no identity header says so.
& (Join-Path $PSScriptRoot 'tools\build-identity.ps1') -BuildDir $build

if ($Test) {
  # A few tests are POSIX shell scripts (`sh` in their add_test). Git for Windows' sh and the tools
  # they call (awk, sha256sum, find) go at the END of PATH, for the tests only: its usr\bin also has
  # a link.exe (coreutils ln) that would shadow MSVC's linker if it came first.
  $gitUsr = Join-Path $env:ProgramFiles 'Git\usr\bin'
  if ((Test-Path (Join-Path $gitUsr 'sh.exe')) -and (($env:PATH -split ';') -notcontains $gitUsr)) { $env:PATH = "$env:PATH;$gitUsr" }
  & ctest --test-dir $build -j $Jobs --output-on-failure
  if ($LASTEXITCODE -ne 0) { Write-Host 'tests failed' -ForegroundColor Red; exit 3 }
}
exit 0
