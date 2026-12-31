#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: a self-contained zip of a built tree -- unzip anywhere, even a path with spaces, and run
  bin\radiance.exe --config profiles\<profile>.yaml.

.DESCRIPTION
    .\win\package.ps1                         build-win\hip -> dist\Brilliance-<version>-<sha>-win64-full.zip
    .\win\package.ps1 -BuildDir build-win\hip -Out artifacts\release

  -Edition Both stages the same engine twice, once with the Full extras below and once
  as -win64-server.zip. -Edition Server requires no Desktop SDK, microPi or BetterBench.
  Full is the default. The plain -win64.zip name is reserved for legacy updaters.
  CPU builds keep -win64-cpu.zip and -win64-server-cpu.zip.
  -ComponentRoot also writes separate owned file trees under a fresh folder for each edition.

  Contents of Full:
    bin\              radiance.exe, brl_engine.dll, rank modules, selected rad-* tools, the HIP runtime
                      (amdhip64_7, amd_comgr, rocm_kpack), libomp, and the VC++ runtime DLLs copied
                      app-locally, so a machine without the redistributable runs it; brl-stacks.exe
                      and matching link maps for the launcher, engine and rank modules
                      (tools\STACKS.md)
    runtime\brt\     the HIP-free supervisor for supported process-per-card launches
    share\radiance\   the plugin home radiance finds beside its bin\ (kernels, architectures,
                      quantizers, vectors), and recipes\, the conversion recipes rad-convert and
                      rad-export use (bin\rad-export.cmd uses bundled Python except for LoRA folding;
                      bin\tekken-to-hf.cmd runs libexec\brilliance\tekken_to_hf.py with runtime\python
                      to make a Mistral release's tokenizer.json from its tekken.json)
    share\radiance-ktq\   KTQ readers and kernels
    share\radiance-opencast\  Opt-in CAST kernels (kernels\opencast.dll) and the bundle tool
                      (python\ocast_cli.py). Trained bundles and the TTC gateway are excluded.
    share\radiance-looper\  Looper's architectures\qwen4exp_fp8.dll and kernels\loopk.dll. Profiles
                      with Looper options use this home ahead of share\radiance.
    share\radiance-ernie55\  ERNIE-5.5's kernel library from RadianceErnie55 (kernels\libr4d_ernie55.dll,
                      plugin\ernie55); serve.ps1 puts it ahead of share\radiance for a profile whose
                      kernels: list names libr4d_ernie55, so no other model loads it
    share\radiance-qwen4\  RadianceQwen4's kernel library (kernels\libr4d_qwen4.dll, plugin\qwen4); serve.ps1
                      puts it ahead of share\radiance for a profile whose kernels: list names libr4d_qwen4
    share\radiance-mesh\  radiance-mesh's NemoChonk architecture and kernels (architectures\mistrallarge5.dll,
                      kernels\libr4d_mesh.dll, plugin\radiance-mesh), for a profile that names the mesh plugin
    share\doc\radiance\  LICENSE, NOTICE and the third-party licenses NOTICE names
    profiles\         the qualified YAML profiles (win\profiles)
    libexec\brilliance\  hfget.ps1, the Hugging Face fetcher a repo-id --model runs (with repo-aliases.json, renamed repositories),
                      resolve-stacks.py, which names brl-stacks' frames from the link maps, and
                      update.ps1, serve.ps1 -Update and Updater.exe -Notice, and settings.ps1,
                      user\settings.json and serve.ps1 -Setup
    libexec\brilliance\recommended.json  what -Setup suggests, from README's tables
                      (win\tools\recommended_quants.py --setup)
    tools\            serve-bg.ps1 and stop-server.ps1: start a server in a console of its own and
                      stop it with Ctrl-Break; serve-pipe.ps1 and pipe_proxy.py: the experimental
                      two-stage pipeline; STACKS.md: reading a hung server
    serve.ps1         start a profile, choosing cards by PCI bus (win\serve.ps1)
    README.txt            Start here for the edition in this folder
    docs\SERVER.md        Server, API clients and Windows services
    docs\SUPPORT.md       Models, hardware and memory
    docs\PERFORMANCE.md   Benchmarks and tuning
    docs\TROUBLESHOOTING.md   Diagnostics, updates and recovery
    docs\REFERENCE.md     Commands, settings and tools
    docs\DASHBOARD.md     Desktop and local chat (Full only)
    docs\PREVIEW.md, docs\SERVICE.md   Model licence notes and compatibility links
    docs\LOOP.md, docs\HC-CASCADE.md  Looper guides for Flash-Next and Qwen4-35B-A3B
    docs\TERMS-OF-USE.md   the terms-of-use template the server shows at /terms, for operators to adopt
                      (win\TERMS-OF-USE.md); the models' full licence texts it points to, which the
                      server shows at /terms/licenses, are in share\doc\radiance\model-licenses\
                      (win\model-licenses)
    MANIFEST.json     the source commit, toolchain, FFmpeg archive, HIP runtime and driver it was
                      built and tested with, and the SHA-256 of every file in the package

  Left out: the plugin SDK (include\, lib\; out-of-tree plugin work uses the build tree's install),
  the Linux-only fetcher (libexec\radiance\hfget.sh), and debug symbols. libexec\brilliance\hfget.ps1
  stays: radiance --model <owner/repo> fetches with it. rad-convert.exe ships; on Windows it uses no
  GPU. rad-export ships with its .cmd and the recipes. rad-tokcheck stays in Full.
  rad-kbench, rad-yaml, rad-schemas and kernel replay fixtures (.rkb) stay in source installs.

  ONE PACKAGE FOR BOTH CHIPS (0.4.5 on): the tree must be built for gfx1201 (Radeon AI PRO R9700,
  RX 9070 series) and gfx1200 (RX 9060 series, a preview), the toolchain's default (win\setup.ps1).
  Every GPU module then holds a code object for each, and the engine loads the card's own
  (core/device/aql_code.cpp). MANIFEST.json lists them (toolchain.gpu_targets). The package carries
  the RDNA4 consumer-card validation kit (RX 9060 and RX 9070 series): docs\VALIDATE-RDNA4.md,
  tools\validate-rdna4.ps1, their 0.4.5 names (docs\VALIDATE-GFX1200.md, tools\validate-gfx1200.ps1)
  and bin\device_test.exe, which the kit runs. A one-chip developer build is refused here.

  The build must be current (win\build.ps1 first): this installs it, it does not build it, and a
  tree whose binaries report another commit than the checkout's HEAD is refused. Every DLL
  a packaged module imports must be in the package or in Windows, or the package is refused. So is
  one whose FFmpeg DLLs are not the archive win\setup.ps1 pins (a build tree configured before
  setup replaced .toolchain\ffmpeg: reconfigure it), and one win\tools\package_audit.py finds
  errors in (licence index, OpenH264 or x264 code, release documents, internal files, hashes).

  Windows PowerShell 5.1 compatible; ASCII only.

.PARAMETER DeveloperInputs
  For local development only. Discover the CRT and use an unverified extracted Desktop SDK.
  The resulting manifest is marked developer_inputs and the release kit refuses it.

.PARAMETER ZipCompression
  Default keeps Windows tar's normal ZIP compression. For local checks, Fast
  uses deflate level 1 and Store skips compression. Both make larger archives.
#>
[CmdletBinding()]
param(
  [ValidateSet('Full', 'Server', 'Both')][string]$Edition = 'Full',
  [string]$BuildDir = '',
  [string]$RuntimeBuildDir = '',
  [string]$Out = '',
  [string]$ComponentRoot = '',
  [switch]$DeveloperInputs,
  [string]$WebView2Sdk = '',
  [string]$UpiExe = '',
  [string]$UpiLicense = '',
  [string]$BetterBenchDir = '',
  [ValidateSet('Default', 'Fast', 'Store')][string]$ZipCompression = 'Default'
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
if (-not $RuntimeBuildDir) { $RuntimeBuildDir = Join-Path $repo 'build-win\brt-package-host' }
if (-not $BuildDir) { $BuildDir = Join-Path $repo 'build-win\hip' }
if (-not $Out) { $Out = Join-Path $repo 'dist' }
$toolchain = Join-Path $repo '.toolchain\toolchain.json'
. (Join-Path $PSScriptRoot 'package-inputs.ps1')
# The kit deliberately junctions .toolchain. Keep its manifest open across
# env.ps1 and the separate launcher builds, which all reread this same file.
$toolchainHandle = $null
try {
if (!$DeveloperInputs) {
  $pins = Read-ReleaseLock
  $toolchainHandle = [IO.File]::Open($toolchain, 'Open', 'Read', 'Read')
  $tc = [IO.File]::ReadAllText($toolchain) | ConvertFrom-Json
  $crt = Resolve-ReleaseCrt $tc $pins
}
if ($Edition -ne 'Server') {
  if (-not $WebView2Sdk) { $WebView2Sdk = Join-Path $repo '.toolchain\webview2' }
  if (-not $UpiExe) { $UpiExe = Join-Path $repo '.toolchain\upi\upi.exe' }
  if (-not $UpiLicense) { $UpiLicense = Join-Path (Get-Item -LiteralPath $UpiExe).DirectoryName 'LICENSE.txt' }
  if (-not $BetterBenchDir) { $BetterBenchDir = Join-Path (Split-Path -Parent $repo) 'BetterBench' }
  $BetterBenchDir = (Resolve-Path -LiteralPath $BetterBenchDir).ProviderPath
  $WebView2Sdk = (Resolve-Path -LiteralPath $WebView2Sdk).ProviderPath
  if (!$DeveloperInputs) { Assert-ReleaseSdk $WebView2Sdk $pins }
  foreach ($inputPath in $UpiExe, $UpiLicense, (Join-Path $WebView2Sdk 'LICENSE.txt'), (Join-Path $WebView2Sdk 'NOTICE.txt')) {
    if (-not (Test-Path -LiteralPath $inputPath -PathType Leaf)) {
      throw "Dashboard packaging input is missing: $inputPath. See win/app/README.md for the pinned local inputs."
    }
  }
}
$BuildDir = (Resolve-Path -LiteralPath $BuildDir).ProviderPath
$cache = Join-Path $BuildDir 'CMakeCache.txt'
if (-not (Test-Path $cache)) { throw "$BuildDir is not a configured build tree" }
if (-not (Test-Path (Join-Path $BuildDir 'bin\radiance.exe'))) { throw "no bin\radiance.exe in $BuildDir -- run win\build.ps1 first" }

$version = 'dev'
$m = Select-String -Path $cache -Pattern '^BRILLIANCE_VERSION:INTERNAL=(.+)$' | Select-Object -First 1
if ($m) { $version = $m.Matches[0].Groups[1].Value }
# The upstream pin, as the binaries report it (win/cmake/RadWindows.cmake, BRILLIANCE_UPSTREAM).
$m = Select-String -Path $cache -Pattern '^BRILLIANCE_UPSTREAM:INTERNAL=(.+)$' | Select-Object -First 1
if (-not $m) { throw "$BuildDir has no BRILLIANCE_UPSTREAM identity; configure the build again" }
$upstreamPin = $m.Matches[0].Groups[1].Value
$sha = (& git -C $repo rev-parse HEAD).Trim()
$short = $sha.Substring(0, 7)
$dirty = [bool](& git -C $repo status --porcelain --untracked-files=no)
$hip = [bool](Select-String -Path $cache -Pattern '^RAD_HIP_FOUND:INTERNAL=(1|TRUE|ON)$' -Quiet) -or
       (Test-Path (Join-Path $BuildDir 'radiance_home\kernels\libr3d.dll')) -or
       (Test-Path (Join-Path $BuildDir 'radiance_home\kernels\libr4d.dll'))
# THE GPU TARGETS. The package is built for exactly gfx1201 and gfx1200, as the build tree's
# RAD_GPU_TARGETS and the toolchain's targets (whose device wheels it was built against) both say.
# A one-chip tree (win\build.ps1 -GpuTargets, or an older one-target toolchain) is refused.
$PackageTargets = @('gfx1201', 'gfx1200')
$gpuTargets = @()
if ($hip) {
  $m = Select-String -Path $cache -Pattern '^RAD_GPU_TARGETS:[A-Z]+=(.*)$' | Select-Object -First 1
  $gpuTargets = @($(if ($m) { $m.Matches[0].Groups[1].Value } else { '' }) -split '[;, ]+' | Where-Object { $_ })
  $tcj = [IO.File]::ReadAllText($toolchain) | ConvertFrom-Json
  $tcTargets = @($(if ($tcj.PSObject.Properties['gpu_targets'] -and $tcj.gpu_targets) { @($tcj.gpu_targets) } else { "$($tcj.gpu_target)" -split '[;, ]+' }) | Where-Object { $_ })
  $sameSet = { param($a, $b) (@($a | Sort-Object -Unique) -join ';') -eq (@($b | Sort-Object -Unique) -join ';') }
  if (-not (& $sameSet $gpuTargets $PackageTargets)) {
    throw "$BuildDir is built for GPU targets '$($gpuTargets -join ';')'; the package needs exactly $($PackageTargets -join ' and ') (win\setup.ps1 -GpuTarget gfx1201,gfx1200, then win\build.ps1 -Flavor hip without -GpuTargets)"
  }
  if (-not (& $sameSet $tcTargets $PackageTargets)) {
    throw "the toolchain is set up for '$($tcTargets -join ';')' and $BuildDir for '$($gpuTargets -join ';')': run win\setup.ps1 -GpuTarget gfx1201,gfx1200 and rebuild"
  }
  $gpuTargets = $PackageTargets
}
# THE BINARIES ARE FROM THIS COMMIT. The package is named after HEAD, but this installs what the
# tree last built; the commit the binaries report (/version, the startup report, a video's tag)
# is the one win/cmake/brl_identity.cmake wrote at that build. A tree built at another commit, or
# from uncommitted changes, is refused.
$idh = Join-Path $BuildDir 'brl\brl_identity.h'
if (Test-Path $idh) {
  $idm = Select-String -Path $idh -Pattern '^#define BRILLIANCE_COMMIT "([^"]+)"' | Select-Object -First 1
  $built = $(if ($idm) { $idm.Matches[0].Groups[1].Value } else { 'unknown' })
  $want = $sha.Substring(0, 12) + $(if ($dirty) { '-dirty' } else { '' })
  if ($built -ne $want) {
    throw "the binaries in $BuildDir report commit ${built}, and the checkout is at ${want}: run win\build.ps1 first"
  }
}
$baseName = "Brilliance-$version-$short$(if ($dirty) { '-dirty' })-win64"
New-Item -ItemType Directory -Force $Out | Out-Null
# Absolute, so the manifest's paths (cut from the stage's full names below) are right for a
# relative -Out too.
$Out = (Resolve-Path -LiteralPath $Out).ProviderPath
if (!$DeveloperInputs) { $null = Get-DirectInputPath $Out }

. (Join-Path $PSScriptRoot 'env.ps1') | Out-Null
$ErrorActionPreference = 'Stop'

# Always build the CPU supervisor from this source. Only its worker links HIP.
if ($hip) {
  if ($dirty -or -not (Test-Path -LiteralPath $idh -PathType Leaf)) {
    throw 'Brilliance Runtime requires a clean GPU build with a source identity.'
  }
  & cmake -S $repo -B $RuntimeBuildDir -G Ninja "-DCMAKE_TOOLCHAIN_FILE=$repo/win/cmake/windows-rocm.cmake" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DRAD_WITH_HIP=OFF -DRAD_BUILD_TESTS=ON
  if ($LASTEXITCODE) { throw 'Brilliance Runtime host configuration failed.' }
  & cmake --build $RuntimeBuildDir --target brt_ppc_host_regression --parallel ([Environment]::ProcessorCount)
  if ($LASTEXITCODE) { throw 'Brilliance Runtime host build or verification failed.' }
}

$desktopBuild = Join-Path $BuildDir 'dashboard-app'
$updaterBuild = Join-Path $BuildDir 'updater'
& (Join-Path $PSScriptRoot 'updater\build.ps1') -Toolchain $toolchain -OutDir $updaterBuild
if (-not $?) { throw 'Updater build failed' }
if ($DeveloperInputs) { $tc = [IO.File]::ReadAllText($toolchain) | ConvertFrom-Json }
$py = $(if ($tc.python -and (Test-Path $tc.python)) { $tc.python } else { 'python' })
$fullOnly = & $py -I -B (Join-Path $PSScriptRoot 'tools\update_policy.py') --full-only-path
if ($LASTEXITCODE -or -not $fullOnly) { throw 'Missing or stale edition policy' }
# Only the rank loads these DLLs. The CMake list also fixes the order in the runtime manifest.
$rankStems = [IO.File]::ReadAllLines((Join-Path $PSScriptRoot 'cmake\rank-modules.txt'))
if ($rankStems.Count -ne 2 -or $rankStems[0] -cne 'service' -or $rankStems[1] -cne 'diagnostics') {
  throw 'Expected rank modules service and diagnostics in that order'
}
$rankModules = @($rankStems | ForEach-Object { "bin/brl_$($_).dll" })
$rankDlls = @('bin/brl_engine.dll') + $rankModules
$rankImages = @('bin/radiance.exe') + $rankDlls
$editions = if ($Edition -eq 'Both') { 'full', 'server' } else { $Edition.ToLowerInvariant() }
foreach ($currentEdition in $editions) {
  $server = $currentEdition -eq 'server'
  $name = $baseName
  if ($server) { $name += '-server' }
  elseif ($hip) { $name += '-full' }
  if (-not $hip) { $name += '-cpu' }
  if ($name -notmatch '^Brilliance-[a-zA-Z0-9._-]+$') { throw "Invalid package name $name" }
  $stage = Join-Path $Out $name
  $zip = Join-Path $Out "$name.zip"
  if (Test-Path -LiteralPath $stage) {
    $existing = Get-Item -LiteralPath $stage -Force
    if ($existing.Parent.FullName -ne $Out -or ($existing.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
      throw "Unsafe staging folder $stage"
    }
    Remove-Item -LiteralPath $stage -Recurse -Force
  }
  New-Item -ItemType Directory -Force $stage | Out-Null
  Write-Host "== install $BuildDir -> $stage"
  & cmake --install $BuildDir --prefix $stage | Out-Null
  if ($LASTEXITCODE -ne 0) { throw 'cmake --install failed' }
  & cmake "-DBRL_BUILD=$BuildDir" "-DBRL_DATA=$stage\share" -P (Join-Path $PSScriptRoot 'cmake\BrilliancePackage.cmake')
  if ($LASTEXITCODE -ne 0) { throw 'installed plugin files differ from expected-package.txt' }

  foreach ($p in 'include', 'lib', 'libexec\radiance') {
    $x = Join-Path $stage $p
    if (Test-Path $x) { Remove-Item -Recurse -Force $x }
  }
  # rad-tune (upstream's kernel-tuning tool) is left out of the package for now (since 2026-12-05):
  # Windows Defender's machine-learning heuristic reports the HIP build of Radiance 2.5.0's rad-tune.exe
  # as Trojan:Win32/Phonzy.A!ml and quarantines it on unpack. No profile, doc step or script uses it; a
  # source build still installs it.
  foreach ($p in 'bin\rad-tune.exe', 'bin\rad-tune.pdb', 'bin\rad-tune.map') {
    $x = Join-Path $stage $p
    if (Test-Path $x) { Remove-Item -Force $x }
  }
  if (Test-Path (Join-Path $stage 'bin\rad-tune.exe')) { throw 'bin\rad-tune.exe is still staged' }

  # Filter only the verified ZIP stage, before collecting DLLs and hashing components.
  # Keep historical Diagnostics ownership intact for repair and rollback.
  $devFile = '(^|/)rad-(drafter|kbench|yaml|schemas)(\.(exe|pdb|map))?$|\.rkb$'
  foreach ($file in Get-ChildItem -LiteralPath $stage -File -Recurse -Force) {
    $rel = $file.FullName.Substring($stage.Length + 1).Replace('\','/')
    if ($rel -match $devFile -or ($server -and $rel -match $fullOnly)) {
      Remove-Item -LiteralPath $file.FullName -Force
    }
  }
  $fixtures = Join-Path $stage 'share\radiance\fixtures'
  if ((Test-Path -LiteralPath $fixtures) -and -not (Get-ChildItem -LiteralPath $fixtures -Force)) {
    [IO.Directory]::Delete($fixtures)
  }
  if ($server) {
    foreach ($dir in 'quantizers', 'recipes') {
      $empty = Join-Path $stage "share\radiance\$dir"
      if (Test-Path -LiteralPath $empty) { [IO.Directory]::Delete($empty) }
    }
  }

  # VC++ runtime, app-local. The whole CRT folder: the STL's satellites (msvcp140_atomic_wait, ...)
  # are imported by whichever module uses that part of the library; the import check holds the
  # package to it.
  $bin = Join-Path $stage 'bin'
  if ($DeveloperInputs) {
    $redist = Get-ChildItem -LiteralPath (Join-Path $env:VCToolsRedistDir 'x64') -Directory -Filter 'Microsoft.VC*.CRT' -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $redist) { throw 'the VC++ runtime DLLs were not found under VCToolsRedistDir' }
    Get-ChildItem -LiteralPath $redist.FullName -Filter *.dll | Copy-Item -Destination $bin
  } else {
    $crt = Resolve-ReleaseCrt $tc $pins
    foreach ($dll in $pins.dlls.PSObject.Properties) {
      $dst = Join-Path $bin $dll.Name
      Copy-PinnedFile (Join-Path $crt $dll.Name) $dst $dll.Value
    }
  }

  # Engine plugins share the loader's bin search path. Keep this inventory
  # separate from private runtimes and helper processes staged below.
  $engineModules = @(Get-ChildItem -LiteralPath $stage -Recurse -File | Where-Object Extension -In '.exe','.dll')

  # THE FFMPEG DLLS ARE THE PINNED BUILD. The install rules name the FFmpeg tree the build was
  # configured against, so a tree configured before win\setup.ps1 replaced .toolchain\ffmpeg (or
  # against another BRILLIANCE_FFMPEG_ROOT) would ship whatever that was. The staged DLLs must be
  # byte-identical to the ones in the toolchain's FFmpeg, and that tree's stamp must be the archive
  # win\setup.ps1 pins.
  $ffRoot = $(if ($tc.PSObject.Properties['ffmpeg_root'] -and $tc.ffmpeg_root) { $tc.ffmpeg_root } else { Join-Path $repo '.toolchain\ffmpeg' })
  $setupText = Get-Content (Join-Path $PSScriptRoot 'setup.ps1') -Raw
  $pin = [regex]::Match($setupText, "key='ffmpeg'; file='([^']+)'[\s\S]*?sha='([0-9a-f]{64})'")
  if (-not $pin.Success) { throw 'the FFmpeg pin was not found in win\setup.ps1' }
  $ffFile = $pin.Groups[1].Value
  $ffSha = $pin.Groups[2].Value
  $stampPath = Join-Path $ffRoot '.archive-sha256'
  $stamp = $(if (Test-Path $stampPath) { ([string](Get-Content -Path $stampPath -TotalCount 1)).Trim() } else { '' })
  if ($stamp -ne $ffSha) {
    throw "$ffRoot is not the pinned FFmpeg ($ffFile, $ffSha; its stamp says '$stamp'): run win\setup.ps1, then win\build.ps1 -Flavor <flavor> to reconfigure"
  }
  $ffDlls = @(Get-ChildItem -Path $bin -File | Where-Object { $_.Name -match '^(avcodec|avformat|avutil|swresample|swscale)-\d+\.dll$' })
  if ($ffDlls.Count -ne 5) { throw "expected the five FFmpeg DLLs in bin\, found $($ffDlls.Count)" }
  foreach ($d in $ffDlls) {
    $ref = Join-Path $ffRoot "bin\$($d.Name)"
    if (-not (Test-Path $ref) -or (Get-FileHash $d.FullName).Hash -ne (Get-FileHash $ref).Hash) {
      throw "bin\$($d.Name) is not the pinned FFmpeg's ($ref): the build tree was configured against another FFmpeg; reconfigure it (win\build.ps1)"
    }
  }
  Write-Host "== ffmpeg: the five DLLs are $ffFile's"

  $stageProfiles = Join-Path $stage 'profiles'
  New-Item -ItemType Directory -Force $stageProfiles | Out-Null
  Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'profiles') |
    Where-Object { $_.Name -ne 'red' } |
    Copy-Item -Recurse -Destination $stageProfiles
  New-Item -ItemType Directory -Force (Join-Path $stage 'tools') | Out-Null
  Copy-Item (Join-Path $PSScriptRoot 'tools\serve-bg.ps1'), (Join-Path $PSScriptRoot 'tools\stop-server.ps1') (Join-Path $stage 'tools')
  Copy-Item (Join-Path $PSScriptRoot 'tools\serve-pipe.ps1'), (Join-Path $PSScriptRoot 'tools\pipe_proxy.py') (Join-Path $stage 'tools')
  Copy-Item (Join-Path $PSScriptRoot 'tools\support-report.ps1') (Join-Path $stage 'tools')
  # A Mistral release (NemoChonk Nano) ships tekken.json, not the tokenizer.json rad-convert reads.
  # tools\tekken_to_hf.py (standard library only) makes it, and bin\tekken-to-hf.cmd runs it with
  # runtime\python. Copied here, not installed by win\cmake\RadWindows.cmake, whose blob the private
  # overlay reviews pin (win\upstream\upstream-pairs.tsv).
  New-Item -ItemType Directory -Force (Join-Path $stage 'libexec\brilliance') | Out-Null
  if (-not $server) {
    Copy-Item (Join-Path $PSScriptRoot '..\tools\tekken_to_hf.py') (Join-Path $stage 'libexec\brilliance')
    Copy-Item (Join-Path $PSScriptRoot 'libexec\tekken-to-hf.cmd') $bin
  }
  Copy-Item (Join-Path $PSScriptRoot 'support\contract\v1\policy.json') (Join-Path $stage 'libexec\brilliance\support-v1.json')
  $required = 'bin\brl-stacks.exe', 'libexec\brilliance\hfget.ps1', 'libexec\brilliance\repo-aliases.json',
              'libexec\brilliance\update.ps1', 'libexec\brilliance\settings.ps1'
  # CMake installs the rank in both editions, including CPU builds. Match the installed
  # bytes to the build before taking maps from it or copying dependencies to the supervisor.
  foreach ($module in $rankImages) {
    $image = Join-Path $BuildDir $module
    $installed = Join-Path $stage $module
    if (!(Test-Path -LiteralPath $installed -PathType Leaf) -or
        (Get-FileHash -LiteralPath $installed).Hash -cne (Get-FileHash -LiteralPath $image).Hash) {
      throw "Missing or mismatched rank image $module"
    }
    if (-not $server) {
      $map = [IO.Path]::ChangeExtension($image, '.map')
      if (!(Test-Path -LiteralPath $map -PathType Leaf) -or
          (Get-Item -LiteralPath $map).LastWriteTimeUtc -lt (Get-Item -LiteralPath $image).LastWriteTimeUtc.AddSeconds(-5)) {
        throw "Missing or stale link map for $module"
      }
      Copy-Item -LiteralPath $map -Destination $bin
    }
  }
  if (-not $server) {
    Copy-Item (Join-Path $PSScriptRoot 'tools\stacks\README.md') (Join-Path $stage 'tools\STACKS.md')
    $required += 'libexec\brilliance\resolve-stacks.py', 'bin\rad-info.exe'
    $required += 'bin\rad-export', 'bin\rad-export.cmd',
                    'bin\tekken-to-hf.cmd', 'libexec\brilliance\tekken_to_hf.py', 'share\radiance\recipes'
  }
  foreach ($need in $required) {
    if (-not (Test-Path (Join-Path $stage $need))) { throw "the install did not produce $need" }
  }
  $docs = New-Item -ItemType Directory -Force (Join-Path $stage 'docs')
  Copy-Item (Join-Path $PSScriptRoot 'AGENT-INSTRUCTIONS.md') $docs.FullName
  Copy-Item (Join-Path $PSScriptRoot 'SERVER.md') $docs.FullName
  Copy-Item (Join-Path $PSScriptRoot 'PREVIEW.md') $docs.FullName
  Copy-Item (Join-Path $PSScriptRoot 'PERFORMANCE.md') $docs.FullName
  Copy-Item (Join-Path $PSScriptRoot 'SERVICE.md') $docs.FullName
  Copy-Item (Join-Path $PSScriptRoot 'SUPPORT.md') $docs.FullName
  Copy-Item (Join-Path $PSScriptRoot 'TROUBLESHOOTING.md') $docs.FullName
  Copy-Item (Join-Path $PSScriptRoot 'TERMS-OF-USE.md') $docs.FullName
  Copy-Item (Join-Path $PSScriptRoot '..\REFERENCE.md') $docs.FullName
  Copy-Item (Join-Path $PSScriptRoot '..\docs\NEMOCHONK.md') $docs.FullName
  Copy-Item (Join-Path $PSScriptRoot '..\docs\LOOP.md') $docs.FullName
  Copy-Item (Join-Path $PSScriptRoot '..\docs\HC-CASCADE.md') $docs.FullName
  $readme = Join-Path $PSScriptRoot $(if ($server) { 'app\README-server.txt' } else { 'app\README.txt' })
  Copy-Item -LiteralPath $readme -Destination (Join-Path $stage 'README.txt')
  if (-not $server) {
    Copy-Item (Join-Path $PSScriptRoot 'DASHBOARD.md') $docs.FullName
  }
  # Full includes the two hardware validation guides.
  if (-not $server) {
    Copy-Item (Join-Path $PSScriptRoot 'rdna4\VALIDATE-RDNA4.md') $docs.FullName
    Copy-Item (Join-Path $PSScriptRoot 'rdna4\VALIDATE-GFX1200.md') $docs.FullName
  }
  if ($hip -and -not $server) {
    # The RDNA4 consumer-card validation kit (RX 9060 and RX 9070 series), its 0.4.5 names
    # (validate-gfx1200.ps1 runs validate-rdna4.ps1; VALIDATE-GFX1200.md points at VALIDATE-RDNA4.md),
    # and device_test, which the kit runs on the card.
    Copy-Item (Join-Path $PSScriptRoot 'rdna4\validate-rdna4.ps1') (Join-Path $stage 'tools')
    Copy-Item (Join-Path $PSScriptRoot 'rdna4\validate-gfx1200.ps1') (Join-Path $stage 'tools')
    $deviceTest = Join-Path $BuildDir 'tests\device_test.exe'
    if (-not (Test-Path -LiteralPath $deviceTest)) { throw "no tests\device_test.exe in $BuildDir -- the package ships it for the RDNA4 validation kit; build it (win\build.ps1 -Flavor hip)" }
    Copy-Item -LiteralPath $deviceTest $bin
  }
  Copy-Item -Recurse (Join-Path $PSScriptRoot 'model-licenses') (Join-Path $stage 'share\doc\radiance\model-licenses')
  Copy-Item (Join-Path $PSScriptRoot 'tools\reload-server.ps1') (Join-Path $stage 'tools')
  Copy-Item (Join-Path $PSScriptRoot 'serve.ps1') $stage
  Copy-Item (Join-Path $PSScriptRoot 'libexec\verified-models.json') (Join-Path $stage 'libexec\brilliance')
  Copy-Item (Join-Path $PSScriptRoot 'libexec\native-local.yaml') (Join-Path $stage 'libexec\brilliance')
  Copy-Item (Join-Path $PSScriptRoot 'cmake\package.tsv') (Join-Path $stage 'libexec\brilliance')
  Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'app\Brilliance Server.cmd') -Destination $stage
  $thirdParty = Join-Path $stage 'share\doc\radiance\third_party'
  New-Item -ItemType Directory -Force $thirdParty | Out-Null
  $pythonStage = & (Join-Path $PSScriptRoot 'app\stage-python.ps1') -Server -StageDir $stage -Toolchain $toolchain
  if (-not $?) { throw 'Shared Python staging failed' }
  if ($server) {
    New-Item -ItemType Directory -Force (Join-Path $stage 'user') | Out-Null
  } else {
    # win/tools/gate_checks/runtime_licences.py checks win/package.ps1 for these two copy rules.
    if (!$DeveloperInputs) { Assert-ReleaseSdk $WebView2Sdk $pins }
    # stage-desktop.ps1 copies the same two texts for the stage-only Desktop build.
    Copy-Item -LiteralPath (Join-Path $WebView2Sdk 'LICENSE.txt') -Destination (Join-Path $thirdParty 'WebView2.LICENSE.txt')
    Copy-Item -LiteralPath (Join-Path $WebView2Sdk 'NOTICE.txt') -Destination (Join-Path $thirdParty 'WebView2.NOTICE.txt')

    # Diagnostics owns BetterBench. Desktop only supplies the optional UI adapter.
    $betterbench = & (Join-Path $PSScriptRoot 'app\stage-betterbench.ps1') -Repo $BetterBenchDir -BuildDir $desktopBuild -PythonDir $pythonStage.pythonDir -Notices $thirdParty
    if (-not $?) { throw 'BetterBench staging failed' }
    $desktopStage = & (Join-Path $PSScriptRoot 'app\stage-desktop.ps1') -StageDir $stage -DesktopBuildDir $desktopBuild -Toolchain $toolchain -WebView2Sdk $WebView2Sdk -UpiExe $UpiExe -UpiLicense $UpiLicense -DeveloperInputs:$DeveloperInputs
    if (-not $?) { throw 'win/app/stage-desktop.ps1 failed' }
  }
  Copy-Item -LiteralPath (Join-Path $updaterBuild 'Updater.exe') -Destination $stage

  # The process host must have a private DLL search directory without HIP.
  # The supervisor uses the same bin\radiance.exe as the CLI and Desktop.
  if ($hip) {
    $rtBuild = (Resolve-Path -LiteralPath $RuntimeBuildDir).Path
    $rtHost = Join-Path $rtBuild 'win\brt\ppc-host\brt_ppc_host.exe'
    $rtId = Join-Path $rtBuild 'brl\brl_identity.h'
    if (-not (Test-Path -LiteralPath $rtHost -PathType Leaf) -or
        -not (Select-String -LiteralPath (Join-Path $rtBuild 'CMakeCache.txt') -Pattern '^RAD_WITH_HIP:STRING=OFF$' -Quiet) -or
        (Get-FileHash -LiteralPath $rtId).Hash -ne (Get-FileHash -LiteralPath $idh).Hash) {
      throw 'Build brt_ppc_host from this commit with HIP off before packaging Brilliance Runtime.'
    }
    $rt = Join-Path $stage 'runtime\brt'
    New-Item -ItemType Directory -Path $rt -Force | Out-Null
    Copy-Item -LiteralPath $rtHost -Destination (Join-Path $rt 'radiance.exe')
    foreach ($lib in Get-ChildItem -LiteralPath $bin -Filter '*.dll' -File) {
      if ($lib.Name -eq 'WebView2Loader.dll' -or "bin/$($lib.Name)" -in $rankDlls) { continue }
      if ($lib.Name -notin 'amdhip64_7.dll','amd_comgr.dll','rocm_kpack.dll') {
        Copy-Item -LiteralPath $lib.FullName -Destination $rt
      }
    }
  }

  Get-ChildItem -Path $stage -Recurse -Filter *.pdb | Remove-Item -Force
  # What serve.ps1 -Setup suggests (a first test, then README's recommended profile for the card
  # count with its download), derived from README now, never copied by hand.
  $recDir = Join-Path $stage 'libexec\brilliance'
  & $py -I (Join-Path $PSScriptRoot 'tools\recommended_quants.py') $repo --setup --out (Join-Path $recDir 'recommended.json')
  if ($LASTEXITCODE -ne 0) { throw "win\tools\recommended_quants.py --setup found problems in README's tables (above); the package was not made" }

  & $py -I -B (Join-Path $PSScriptRoot 'tools\model_catalog.py') --stage $stage
  if ($LASTEXITCODE -ne 0) { throw 'win\tools\model_catalog.py --stage failed; the package was not made' }

  # Keep the package's plugin home unambiguous for the Windows loader.
  $shareDir = Join-Path $stage 'share'
  foreach ($path in (Join-Path $shareDir 'radiance-q4g'), (Join-Path $shareDir 'radiance-gguf'),
                    (Join-Path $stage 'tools\gguf-coder'), (Join-Path $shareDir 'brilliance'),
                    (Join-Path $shareDir 'radiance_home'), (Join-Path $stage 'radiance_home')) {
    if (Test-Path -LiteralPath $path) { throw "package plugin layout: unexpected '$path'; check the plugin inventory in win/cmake/package.tsv" }
  }

  foreach ($item in Get-ChildItem -LiteralPath $stageProfiles -Recurse -Force) {
    if ($item.Name -like '*-b32*' -or ($item.PSIsContainer -and $item.Name -eq 'red')) {
      throw "package profile layout: unexpected '$($item.FullName)'; keep the test machine's bus-32 variants out of the package"
    }
  }

  # Capture the staged DLLs' own declarations before hashing the package.
  # Keep separate homes separate, including same-stem overrides.
  Push-Location -LiteralPath $stage
  try {
    $dirs = @(Get-ChildItem -Path 'share\*\architectures' -Directory | Sort-Object FullName |
      ForEach-Object { "share/$($_.Parent.Name)/architectures" })
    if (-not $dirs.Count) { throw 'Missing architecture directories' }
    # Index the package's own DLLs with the build tool. Server never stages the inspector.
    $index = & (Join-Path $BuildDir 'bin\rad-info.exe') --architecture-index @dirs
    if ($LASTEXITCODE -ne 0 -or -not $index) { throw 'Architecture indexing failed' }
    [IO.File]::WriteAllText((Join-Path $stage 'share\architecture-index.json'), ($index -join [char]10), [Text.UTF8Encoding]::new($false))
  } finally { Pop-Location }

  # EVERY DLL A PACKAGED MODULE IMPORTS IS IN THE PACKAGE OR IN WINDOWS. Delay-loaded imports are left
  # out: a plugin's delay-load of brilliance_host.dll is bound to the running exe by the hook.
  $readobj = Join-Path (Split-Path (Get-Command clang++).Source) 'llvm-readobj.exe'
  $mods = $engineModules + @((Get-Item -LiteralPath (Join-Path $stage 'Updater.exe')))
  if (-not $server) {
    $mods += @((Get-Item -LiteralPath (Join-Path $stage 'tools\upi\upi.exe')),
                             (Get-Item -LiteralPath (Join-Path $stage 'Brilliance Desktop.exe')),
                             (Get-Item -LiteralPath (Join-Path $bin 'BrillianceDashboard.exe')),
                             (Get-Item -LiteralPath (Join-Path $bin 'WebView2Loader.dll')))
  }
  if ($hip) { $mods += @(Get-ChildItem -LiteralPath $rt -File | Where-Object { $_.Extension -in '.dll','.exe' }) }
  $sys = Join-Path $env:SystemRoot 'System32'
  $missing = New-Object System.Collections.Generic.List[string]
  foreach ($x in $mods) {
    $inImport = $false
    $imports = & $readobj --coff-imports $x.FullName
    if ($LASTEXITCODE) { throw "could not inspect imports for $($x.FullName)" }
    foreach ($line in $imports) {
      if ($line -match '^\s*(Delay)?Import \{') { $inImport = -not $Matches[1]; continue }
      if ($inImport -and $line -match '^\s*Name: (\S+)$') {
        $n = $Matches[1].ToLowerInvariant()
        $inImport = $false
        if ($n.StartsWith('api-ms-') -or $n.StartsWith('ext-ms-')) { continue }
        if (Test-Path -LiteralPath (Join-Path $x.DirectoryName $n) -PathType Leaf) { continue }
        if ($x -in $engineModules -and (Test-Path -LiteralPath (Join-Path $bin $n) -PathType Leaf)) { continue }
        # A developer machine's installed VC redistributable can mask an incomplete private directory.
        if ($n -notmatch '^(msvcp|vcruntime|concrt)14' -and (Test-Path -LiteralPath (Join-Path $sys $n) -PathType Leaf)) { continue }
        $missing.Add("$($x.FullName) -> $n")
      }
    }
  }
  if ($missing.Count) {
    throw ("modules import DLLs that are neither in the package nor in Windows:`n  " + (($missing | Sort-Object -Unique) -join "`n  "))
  }
  Write-Host "== imports: every DLL the $($mods.Count) modules import is in the package or in Windows"

  # The manifest: what this was built from and with, and every file's hash.
  $clangv = ((& clang++ --version) | Select-Object -First 1)
  $hipv = (Get-Item (Join-Path $bin 'amdhip64_7.dll') -ErrorAction SilentlyContinue).VersionInfo.FileVersion
  $drv = (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'Radeon' -and $_.Name -notmatch 'Graphics$' } | Select-Object -First 1).DriverVersion
  $files = [ordered]@{}
  foreach ($f in (Get-ChildItem -LiteralPath $stage -Recurse -File | Sort-Object FullName)) {
    $rel = $f.FullName.Substring($stage.Length + 1).Replace('\', '/')
    $files[$rel] = (Get-FileHash -Algorithm SHA256 -LiteralPath $f.FullName).Hash.ToLowerInvariant()
  }
  $manifest = [ordered]@{
    package        = $name
    edition        = $currentEdition
    brilliance     = $version
    source_commit  = $sha
    source_dirty   = $dirty
    upstream       = "radiance $upstreamPin"
    built          = (Get-Date).ToString('s')
    toolchain      = [ordered]@{ rocm = $tc.rocm_version; gpu_targets = @($gpuTargets); clang = $clangv;
                                 msvc = $tc.msvc_toolset; windows_sdk = $tc.windows_sdk; archives = $tc.archives }
    ffmpeg         = [ordered]@{ archive = $ffFile; sha256 = $ffSha }
    hip_runtime    = $hipv
    driver_on_build_machine = $drv
    files          = $files
  }
  if (!$DeveloperInputs) {
    $manifest['verified_inputs'] = Get-VerifiedInputs $pins $server
  } else { $manifest['developer_inputs'] = $true }
  if (-not $server) {
    $manifest['betterbench'] = $betterbench
    if ($desktopStage.upi.sha256 -cne $files.'tools/upi/upi.exe') { throw 'microPi executable changed after staging' }
    $manifest['upi'] = $desktopStage.upi
  }
  # README.txt has a different source for each edition. Check it separately
  # before comparing all shared payloads, including the external updater.
  if ($files.'README.txt' -ne (Get-FileHash -LiteralPath $readme -Algorithm SHA256).Hash) {
    throw "Incorrect README.txt for $currentEdition"
  }
  if ($Edition -eq 'Both') {
    if (-not $server) {
      $shared = @{}
      foreach ($path in $files.Keys) {
        if ($path -ne 'README.txt' -and $path -notmatch $fullOnly) { $shared[$path] = $files[$path] }
      }
    } else {
      foreach ($path in $files.Keys) {
        if ($path -eq 'README.txt') { continue }
        if ($shared[$path] -cne $files[$path]) { throw "Server file missing or different in Full: $path" }
        $shared.Remove($path)
      }
      if ($shared.Count) { throw "Missing shared files in Server: $($shared.Keys -join ', ')" }
      Write-Host "== editions: all $($files.Count - 1) shared files are byte-identical"
    }
  }
  if ($hip) {
    $manifest['brilliance_runtime'] = [ordered]@{
      schema = 4; supervisor = 'runtime/brt/radiance.exe'; rank = 'bin/radiance.exe'
      engine = 'bin/brl_engine.dll'; modules = $rankModules
      device = 'brt-hip'; mode = 'integrated'; source_commit = $sha
    }
  }
  # UTF-8 without a byte-order mark (Windows PowerShell 5.1's Set-Content -Encoding UTF8 writes one,
  # which strict JSON readers refuse).
  [IO.File]::WriteAllText((Join-Path $stage 'MANIFEST.json'), ($manifest | ConvertTo-Json -Depth 6), (New-Object Text.UTF8Encoding $false))

  & $py -I -B (Join-Path $PSScriptRoot 'tools\update_policy.py') --check-stage $stage
  if ($LASTEXITCODE -ne 0) { throw 'Updater compatibility policy is stale' }
  # Deterministic component ownership/compatibility contract inside MANIFEST.json.
  & $py -I -B (Join-Path $PSScriptRoot 'engine\components.py') --stage $stage --root $repo
  if ($LASTEXITCODE -ne 0) { throw 'win\engine\components.py --stage failed; the package was not made' }
  & $py -I -B (Join-Path $PSScriptRoot 'engine\components.py') --stage $stage --root $repo --check
  if ($LASTEXITCODE -ne 0) { throw 'win\engine\components.py --stage --check failed; the package was not made' }

  if (!$DeveloperInputs) {
    # Check the serialized manifest after the component writer as release intake does.
    $written = [IO.File]::ReadAllText((Join-Path $stage 'MANIFEST.json')) | ConvertFrom-Json
    Assert-ReleasePackageInputs $written $currentEdition $stage $pins
  }
  if ($ComponentRoot) {
    $output = Join-Path $ComponentRoot $name
    & $py -I -B (Join-Path $PSScriptRoot 'tools\stage_components.py') $stage $output
    if ($LASTEXITCODE -ne 0) { throw 'Product staging failed' }
  }

  # THE AUDIT (win\tools\package_audit.py), on the staged folder before it is zipped: every DLL in the
  # licence index, no OpenH264 or x264 code, the release documents docs_check.py covers and no
  # others, nothing internal, the manifest's hashes. Any error refuses the package.
  & $py -I (Join-Path $PSScriptRoot 'tools\package_audit.py') $stage
  if ($LASTEXITCODE -ne 0) { throw 'the package audit found errors (above); the package was not zipped' }

  & $py -I -B (Join-Path $PSScriptRoot 'tools\model_catalog.py') --stage $stage --check
  if ($LASTEXITCODE -ne 0) { throw 'win\tools\model_catalog.py --stage --check failed; the package was not zipped' }

  foreach ($asset in $zip, "$zip.sha256") {
    if (Test-Path -LiteralPath $asset) { Remove-Item -LiteralPath $asset -Force }
  }
  Write-Host "== zip -> $zip"
  # tar.exe (bsdtar, in Windows since 1803), not Compress-Archive: Windows PowerShell 5.1's writes entry
  # names with backslashes, which other unzippers take as one long file name. Windows' own, by full
  # path: from Git Bash, PATH finds Git's GNU tar first, which reads "C:" as a remote host.
  $tar = Join-Path $env:SystemRoot 'System32\tar.exe'
  if (-not (Test-Path -LiteralPath $tar)) { throw "Windows' tar.exe is missing ($tar; in Windows since 1803); the package was not zipped" }
  $top = @(Get-ChildItem -LiteralPath $stage | ForEach-Object { $_.Name })
  $zipOptions = @()
  if ($ZipCompression -eq 'Fast') { $zipOptions = @('--options', 'zip:compression-level=1') }
  if ($ZipCompression -eq 'Store') { $zipOptions = @('--options', 'zip:compression=store') }
  & $tar -a -c @zipOptions -f $zip -C $stage @top
  if ($LASTEXITCODE -ne 0) { throw "$tar failed to write the zip" }
  $mb = [math]::Round((Get-Item -LiteralPath $zip).Length / 1MB, 1)
  Write-Host "done: $zip ($mb MiB, $($files.Count) files)"
  $digest = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLowerInvariant()
  [IO.File]::WriteAllText("$zip.sha256", "$digest  $name.zip`n", [Text.UTF8Encoding]::new($false))
}
} finally {
  if ($toolchainHandle) { $toolchainHandle.Dispose() }
}
