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
.PARAMETER CompilerCache
  default honors the local host-ci opt-in above. off forces uncached compiles.
  ccache opts into Windows x86-64 ccache 4.14.4 for C and C++ in either flavor.
  HIP device code remains uncached. Missing or unusable caches warn and fall back.
  Use a fresh tree for baselines and after any previous CCACHE_BASEDIR builds.
.PARAMETER CacheRoot
  Directory containing ccache.exe under project artifacts (default subfolder compiler-cache).
  The store subdirectory has a 5 GiB automatic cleanup limit. Worktrees can share
  a manager checkout's store, with independent keys for each absolute checkout path.
.PARAMETER Target
  Build only these targets.
.PARAMETER Provider
  Build a native provider and its prerequisites only (engine or ktq).
  The engine includes radiance, rad-info, rad-convert, rad-schemas and stock plugins.
.PARAMETER StageDir
  With -Provider, install that native component to a new or empty prefix.
  This is a build check only. It does not create a ZIP or update an installation.
.PARAMETER KeepGoing
  Keep building past failures (ninja -k 0), to collect every error in one pass.
.PARAMETER GpuTargets
  hip only: build device code for these targets instead of the toolchain's (win\setup.ps1
  -GpuTarget), for example -GpuTargets gfx1201 for a faster one-chip developer build. On a
  separate RDNA3 toolchain (a concrete gfx1100, gfx1101 or gfx1102 wheel installed by setup)
  use -GpuTargets gfx1102 for an exact-chip build or -GpuTargets gfx11-generic for the RDNA3
  baseline code object. A list may be comma or semicolon separated. RDNA3 and RDNA4 cannot be
  mixed in one build; a package (win\package.ps1) needs the toolchain's full RDNA4 list.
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
  [ValidateSet('engine', 'ktq')][string]$Provider,
  [ValidateNotNullOrEmpty()][string]$StageDir,
  [ValidateSet('default', 'off', 'ccache')][string]$CompilerCache = 'default',
  [ValidateNotNullOrEmpty()][string]$CacheRoot
)
$ErrorActionPreference = 'Continue'
$repo = Split-Path -Parent $PSScriptRoot
function Assert-EmptyProviderStage([string]$Path) {
  if (Test-Path -LiteralPath $Path -ErrorAction Stop) {
    $item = Get-Item -LiteralPath $Path -Force -ErrorAction Stop
    if (-not $item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
        (Get-ChildItem -LiteralPath $Path -Force -ErrorAction Stop | Select-Object -First 1)) {
      throw "Provider staging needs a new or empty directory: $Path"
    }
  }
}
if ($Provider) {
  if ($Target -or $Test) { throw '-Provider cannot be combined with -Target or the full -Test suite.' }
  $Provider = $Provider.ToLowerInvariant()
  $Target = "brl-$Provider"
}
if ($StageDir) {
  if (-not $Provider) { throw '-StageDir requires -Provider.' }
  $StageDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($StageDir)
  Assert-EmptyProviderStage $StageDir
}
. (Join-Path $PSScriptRoot 'env.ps1')

$build = Join-Path $repo "build-win\$Flavor"
# Ninja leaves removed targets in the live discovery directories on incremental builds.
foreach ($relative in 'radiance_home\architectures\qwen4exp_gguf.dll', 'radiance_home\quantizers\ggufimport.dll',
                      'radiance_home_q4g\kernels\q4g_kernels.dll') {
  $retired = Join-Path $build $relative
  if (Test-Path -LiteralPath $retired) {
    throw "Retired plugin remains in the build tree. Move $retired outside the build tree and rebuild."
  }
}
if ($Reconfigure -and (Test-Path (Join-Path $build 'CMakeCache.txt'))) { Remove-Item -Force (Join-Path $build 'CMakeCache.txt') }
$hip = $(if ($Flavor -eq 'hip') { 'ON' } else { 'OFF' })
$cfg = @('-S', $repo, '-B', $build, '-G', 'Ninja',
         "-DCMAKE_TOOLCHAIN_FILE=$repo\win\cmake\windows-rocm.cmake",
         '-DCMAKE_BUILD_TYPE=RelWithDebInfo', "-DRAD_WITH_HIP=$hip")
if ($GpuTargets) {
  $env:BRILLIANCE_GPU_TARGETS = (@($GpuTargets | ForEach-Object { "$_" -split '[,; ]+' } | Where-Object { $_ }) -join ';')
  Write-Host "GPU targets for this build: $env:BRILLIANCE_GPU_TARGETS (-GpuTargets)" -ForegroundColor Yellow
}
function Assert-KernelFamily([string[]]$Chips, [string]$Kernels) {
  # CMake does not remove DLLs belonging to targets omitted by a later configure.
  # The engine would still discover those kernels when loading the source tree.
  $rdna3 = $Chips -match '^(gfx110[012]|gfx11-generic)$'
  $rdna4 = $Chips -match '^gfx12'
  if ($rdna3 -and $rdna4) { throw 'Build RDNA3 and RDNA4 in separate checkouts.' }
  if ((-not $rdna3 -and (Test-Path -LiteralPath (Join-Path $Kernels 'libr3d.dll'))) -or
      (-not $rdna4 -and (Test-Path -LiteralPath (Join-Path $Kernels 'libr4d.dll')))) {
    throw "Incompatible kernels remain in $Kernels. Move the old build-win\hip folder aside before switching GPU families."
  }
}
if ($Flavor -eq 'hip') {
  Assert-KernelFamily ($env:BRILLIANCE_GPU_TARGETS -split ';') (Join-Path $build 'radiance_home\kernels')
  foreach ($key in 'RAD_GPU_TARGETS','GPU_TARGETS','CMAKE_HIP_ARCHITECTURES') {
    $cfg += "-D$key=$env:BRILLIANCE_GPU_TARGETS"
  }
}
. (Join-Path $PSScriptRoot 'tools\build_cache.ps1')
$cachePlan = Start-BuildCache $repo $Flavor $CompilerCache $CacheRoot
try {
  $cfg += $cachePlan.Config
  & cmake @cfg
  if ($LASTEXITCODE -ne 0) { Write-Host 'configure failed' -ForegroundColor Red; exit 1 }

  $b = @('--build', $build, '-j', $Jobs)
  if ($Target) { $b += @('--target') + $Target }
  if ($KeepGoing) { $b += @('--', '-k', '0') }
  & cmake @b
  if ($LASTEXITCODE -ne 0) { Write-Host 'build failed' -ForegroundColor Red; exit 2 }
} finally {
  Stop-BuildCache $cachePlan
}
# The commit the binaries carry, as one line, so the build log names what it built (the release's
# G1.build gate binds the log to the candidate by it). A build with no identity header says so.
if (-not $Provider -or $Provider -eq 'engine') {
  & (Join-Path $PSScriptRoot 'tools\build-identity.ps1') -BuildDir $build
}

if ($StageDir) {
  Assert-EmptyProviderStage $StageDir
  & cmake --install $build --prefix $StageDir --component "brl-$Provider"
  if ($LASTEXITCODE -ne 0) { throw "Failed to stage $Provider" }
  & cmake "-DBRL_BUILD=$build" "-DBRL_DATA=$StageDir\share" "-DBRL_PROVIDER=$Provider" -P (Join-Path $PSScriptRoot 'cmake\BrilliancePackage.cmake')
  if ($LASTEXITCODE -ne 0) { throw "Invalid $Provider stage" }
}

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
