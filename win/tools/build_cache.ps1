#Requires -Version 5.1
# Shared by win/build.ps1 and the isolated compiler probe. A nested worktree
# may use its manager's artifacts directory as well as its own.
function Resolve-BuildCacheRoot([string]$Repo, [string]$CacheRoot) {
  $ErrorActionPreference = 'Stop'
  $roots = @(Join-Path $Repo 'artifacts')
  $parent = Split-Path -Parent $Repo
  if ((Split-Path -Leaf $parent) -eq 'worktrees' -and (Split-Path -Leaf (Split-Path -Parent $parent)) -eq 'artifacts') {
    $roots += Split-Path -Parent $parent
  }
  if (-not $CacheRoot) { $CacheRoot = Join-Path $roots[0] 'compiler-cache' }
  $path = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($CacheRoot).TrimEnd('\')
  if ($path -match '[;$%]' -or $path -notmatch '^[a-z]:\\') { throw 'Invalid compiler cache path' }
  foreach ($root in $roots) {
    if (-not $path.StartsWith("$root\", [StringComparison]::OrdinalIgnoreCase)) { continue }
    for ($part = $path; $part -ne (Split-Path -Parent $root); $part = Split-Path -Parent $part) {
      if ((Test-Path -LiteralPath $part) -and
          ((Get-Item -Force -LiteralPath $part).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Compiler cache cannot use a junction or symlink: $part"
      }
    }
    return $path
  }
  throw 'Choose a cache directory below this checkout or its manager checkout artifacts directory.'
}

function Get-BuildCacheKey([string]$Repo, [string]$Flavor) {
  # Put toolchain changes on Ninja's command line too. Hash the two 110 MiB
  # drivers once per build instead of once per translation unit. Keep absolute
  # checkout identity even where -ffile-prefix-map normalizes debug paths.
  $inputs = @('brilliance-v1', $Repo, $Flavor, $env:HIP_PATH, $env:VCToolsInstallDir,
              $env:VCToolsVersion, $env:WindowsSdkDir, $env:WindowsSDKVersion,
              $env:INCLUDE, $env:CPATH, $env:C_INCLUDE_PATH, $env:CPLUS_INCLUDE_PATH)
  if ($Flavor -eq 'hip') { $inputs += $env:BRILLIANCE_GPU_TARGETS }
  foreach ($path in "$Repo\.toolchain\toolchain.json", "$env:HIP_CLANG_PATH\clang.exe", "$env:HIP_CLANG_PATH\clang++.exe") {
    $inputs += (Get-FileHash -LiteralPath $path -ErrorAction Stop).Hash
  }
  $sha = [Security.Cryptography.SHA256]::Create()
  try {
    $bytes = [Text.Encoding]::UTF8.GetBytes(($inputs -join [char]0))
    return [BitConverter]::ToString($sha.ComputeHash($bytes)).Replace('-','')
  } finally { $sha.Dispose() }
}

function Start-BuildCache([string]$Repo, [string]$Flavor, [string]$Mode, [string]$CacheRoot) {
  $ErrorActionPreference = 'Stop'
  # find_program in the top-level project otherwise finds a PATH ccache and
  # FORCEs both CXX and HIP launchers, even if we passed empty values.
  $plan = @{
    Config = @('-DRAD_CCACHE_PROGRAM:FILEPATH=', '-DCMAKE_HIP_COMPILER_LAUNCHER:STRING=')
    Saved = @{}
    Active = $false
    Conf = $null
  }
  $launcher = ''
  if ($Mode -eq 'default' -and $Flavor -eq 'host' -and
      (Test-Path -LiteralPath "$Repo\.toolchain\host-ci\ccache.exe" -PathType Leaf)) {
    # Restore RadWindows.cmake's normal (non-cache) host-ci variables on
    # transition from an explicit mode. Its no-symbols file is independent.
    $plan.Config += '-UCMAKE_C_COMPILER_LAUNCHER','-UCMAKE_CXX_COMPILER_LAUNCHER'
    Write-Host 'Compiler cache: legacy host-ci C/C++'
    return $plan
  }
  if ($Mode -eq 'ccache') {
    try {
      # Per-target compiler launcher expressions require CMake 3.25.
      $version = & cmake.exe --version | Select-Object -First 1
      if ($version -notmatch '^cmake version (\d+\.\d+)' -or [version]$Matches[1] -lt [version]'3.25') {
        throw 'CMake 3.25 or later is required for isolated cache entries'
      }
      $root = Resolve-BuildCacheRoot $Repo $CacheRoot
      $exe = Join-Path $root 'ccache.exe'
      # Portable Windows x86-64 ccache 4.14.4 from github.com/ccache/ccache.
      if ((Get-FileHash -LiteralPath $exe).Hash -ne '1C9404CF061C3955F79941C30C0CA0A5040F20B5E4BAB57B4BA995C6B2FE7A6E') {
        throw "Expected official Windows x86-64 ccache 4.14.4 at $exe"
      }
      $store = Resolve-BuildCacheRoot $Repo "$root\store"
      [void][IO.Directory]::CreateDirectory($store)
      $key = Get-BuildCacheKey $Repo $Flavor
      foreach ($item in Get-ChildItem Env: | Where-Object Name -like 'CCACHE_*') {
        $plan.Saved[$item.Name] = $item.Value
        Remove-Item -LiteralPath "Env:$($item.Name)"
      }
      $plan.Log = Join-Path $store ("stats-" + [guid]::NewGuid().ToString('N') + '.log')
      $plan.Conf = $plan.Log + '.conf'
      [IO.File]::WriteAllLines($plan.Conf, @("cache_dir = $store", 'max_size = 5GiB'))
      $env:CCACHE_CONFIGPATH = $plan.Conf
      $env:CCACHE_STATSLOG = $plan.Log
      & $exe --show-stats | Out-Null
      if ($LASTEXITCODE) { throw "ccache preflight failed ($LASTEXITCODE)" }
      # Preprocess on every lookup. A newly created, higher-priority header
      # can shadow one from an earlier compilation. Preserve absolute __FILE__
      # and hash preprocessed generated IDs only in units consuming those IDs.
      # CodeView embeds the object path. Two targets can compile the same input
      # with identical options and distinct -o paths, which ccache otherwise shares.
      $launcher = @($exe, 'namespace=$<TARGET_PROPERTY:NAME>', "cache_dir=$store", 'max_size=5GiB', 'remote_storage=', 'base_dir=',
                    'direct_mode=false', 'depend_mode=false', "compiler_check=string:$key") -join ';'
      $launcher = $launcher.Replace('\','/')
      $plan.Active = $true
      $plan.Exe = $exe
      Write-Host "Compiler cache: ccache 4.14.4 C/C++ only, HIP uncached, 5 GiB at $store (key $key)"
    } catch {
      Write-Warning "Compiler cache unavailable: $_ Building uncached."
    }
  } else {
    Write-Host 'Compiler cache: off'
  }
  foreach ($lang in 'C','CXX') { $plan.Config += "-DCMAKE_$($lang)_COMPILER_LAUNCHER:STRING=$launcher" }
  return $plan
}

function Stop-BuildCache($Plan) {
  try {
    if ($Plan.Active) {
      if (Test-Path -LiteralPath $Plan.Log) {
        Write-Host 'Compiler cache statistics for this build:'
        & $Plan.Exe --show-log-stats
      } else { Write-Host 'Compiler cache: no statistics recorded for this build' }
      & $Plan.Exe --show-stats
    }
  } finally {
    if ($Plan.Conf) {
      Remove-Item Env:CCACHE_CONFIGPATH,Env:CCACHE_STATSLOG -ErrorAction SilentlyContinue
      Remove-Item -LiteralPath $Plan.Log,$Plan.Conf -ErrorAction SilentlyContinue
    }
    foreach ($item in $Plan.Saved.GetEnumerator()) { Set-Item -LiteralPath "Env:$($item.Key)" -Value $item.Value }
  }
}
