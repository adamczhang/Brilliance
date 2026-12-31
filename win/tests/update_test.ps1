#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: serve.ps1 -Update and the standalone notice (win\libexec\update.ps1) against fake releases
  served from files -- a fresh unzipped package that is up to date, its first update (the folder
  becomes versions\ + current, the user's profiles and files kept), a checksum mismatch, a missing
  .sha256 and a package that does not hold together refused with nothing changed, a running server
  refused (by its path through a junction too), the next update and the pruning, -Rollback, an
  interrupted switch repaired, the channel, a Scoop-style layout, and the notice's once-a-day cache,
  its opt-outs and its silence offline. The standalone Updater's exclusive -Inspect, -Verify and
  -Repair modes are also exercised against flat and versioned component-contract packages.
  Junctions are only ever unlinked: their targets survive.
.DESCRIPTION
  ctest runs it (win\tests\CMakeLists.txt); no build, no card, no network:
    powershell -File win\tests\update_test.ps1
  With an actual locally built root Updater.exe, the same offline mock feed also exercises
  Updater.exe -WhatIf, -Update and -Rollback (headless consent) across in-use first conversion:
    powershell -File win\tests\update_test.ps1 -UpdaterExe <path-to-Updater.exe>
  The packages are fixtures (a stub bin\radiance.exe that never runs, the checkout's serve.ps1 and
  update.ps1, a MANIFEST.json), zipped with Windows' tar.exe; the release list is a JSON file named
  by BRILLIANCE_UPDATE_API (a file: URI), and BRILLIANCE_UPDATE_TEST_PROCS stands in for the running
  processes. An elevated update.ps1 ignores both and would ask GitHub, so this refuses to run in an
  elevated shell; the elevated case runs here with the elevation test and the download replaced.
  Writes under RAD_TEST_TMPDIR (else the system temp folder). Exit 0 when every check holds, 1
  otherwise.
#>
param([string]$UpdaterExe = '', [ValidateSet('All', 'Upgrade', 'Repair')][string]$Part = 'All')
$ErrorActionPreference = 'Stop'
if ((New-Object Security.Principal.WindowsPrincipal ([Security.Principal.WindowsIdentity]::GetCurrent())).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
  Write-Host 'update_test: run it from a shell that is not elevated (an elevated update takes releases from GitHub only)'
  exit 1
}
$win = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$script:updaterExe = ''
if ($UpdaterExe) {
  if (-not (Test-Path -LiteralPath $UpdaterExe -PathType Leaf)) { throw "-UpdaterExe not found: $UpdaterExe" }
  $script:updaterExe = (Resolve-Path -LiteralPath $UpdaterExe).Path
}
$script:failed = 0
$script:checks = 0
function Check([bool]$ok, [string]$what) {
  $script:checks++
  if (-not $ok) { $script:failed++; Write-Host "  FAIL $what" }
}
function Has([string]$text, [string]$part) { return $text.Contains($part) }
function Sha([string]$p) { (Get-FileHash -Algorithm SHA256 -LiteralPath $p).Hash.ToLowerInvariant() }
function IsLink([string]$p) { try { return [bool]([IO.File]::GetAttributes($p) -band [IO.FileAttributes]::ReparsePoint) } catch { return $false } }
function LinkTarget([string]$p) { $t = "$(@((Get-Item -LiteralPath $p -Force).Target)[0])"; if ($t.StartsWith('\??\')) { $t = $t.Substring(4) }; return $t.TrimEnd('\') }
function ReadJson([string]$p) { ConvertFrom-Json ([IO.File]::ReadAllText($p)) }
$utf8 = New-Object Text.UTF8Encoding($false)
function WriteText([string]$p, [string]$t) { [void][IO.Directory]::CreateDirectory((Split-Path -Parent $p)); [IO.File]::WriteAllText($p, $t, $utf8) }
function HasAny([string]$text, [string[]]$parts) { foreach ($p in $parts) { if ($text.Contains($p)) { return $true } }; return $false }
# Deterministic component contracts for mock packages, mirroring win\engine\components.py.
# Use the checkout's catalog independently of the updater's frozen inventory.
$script:pluginOwners = @{}
$script:combinedPaths = @{}
$script:combinedOwners = @{}
$script:gpuOnly = @{}
foreach ($row in (Import-Csv -LiteralPath (Join-Path $win 'cmake\package.tsv') -Delimiter ([char]9))) {
  if ($row.when -notin 'always', 'x86_64', 'gfx', 'gfx12' -or $row.install_home -eq '-') { continue }
  $owner = $row.project
  if ($owner -in 'radiance', 'spechub', 'glm', 'relicy2k') { $owner = 'engine' }
  foreach ($name in ($row.files -split ' ')) {
    # Keep just the two required stock architectures from the long Radiance row.
    if ($row.project -eq 'radiance' -and $row.kind -eq 'architectures' -and
        $name -notin 'qwen4exp_fp8.dll', 'ernie55.dll') { continue }
    $path = "share/$($row.install_home)/$($row.kind)/$name"
    $script:pluginOwners[$path] = $owner
    if ($owner -eq 'ktq') {
      $oldPath = "share/radiance/$($row.kind)/$name"
      $script:combinedPaths[$path] = $oldPath
      $script:combinedOwners[$oldPath] = $owner
    }
    if ($row.when -like 'gfx*') { $script:gpuOnly[$path] = $true }
  }
}
foreach ($suffix in '.LICENSE', '.NOTICE', '-exllamav3.LICENSE', '-ggml.LICENSE') {
  $script:pluginOwners["share/doc/radiance/third_party/radiance-ktq$suffix"] = 'ktq'
}
$script:pluginOwners['share/doc/radiance/third_party/NemoSand.LICENSE'] = 'nemosand'
function UpdOwner([string]$p, [switch]$Legacy) {
  if ($p -cin @('Updater.exe', 'libexec/brilliance/update.ps1')) { return 'updater' }
  if ($p -eq 'Brilliance Desktop.exe' -or $p.StartsWith('dashboard/') -or
      $p -cin @('bin/BrillianceDashboard.exe', 'bin/WebView2Loader.dll', 'tools/dashboard.ps1',
                'share/doc/radiance/third_party/WebView2.LICENSE.txt',
                'share/doc/radiance/third_party/WebView2.NOTICE.txt')) { return 'desktop' }
  if ($p.StartsWith('profiles/') -or
      $p -cin @('libexec/brilliance/recommended.json', 'libexec/brilliance/model-catalog.json',
                'libexec/brilliance/repo-aliases.json')) { return 'catalog' }
  if ($p -cin @('share/doc/radiance/third_party/betterbench.LICENSE',
                'share/doc/radiance/third_party/numpy.LICENSE.txt')) { return 'betterbench' }
  if ($p.StartsWith('runtime/python/Lib/site-packages/')) {
    $tail = $p.Substring('runtime/python/Lib/site-packages/'.Length)
    if ($tail.StartsWith('betterbench/') -or $tail.StartsWith('numpy/') -or $tail.StartsWith('numpy.libs/') -or $tail.StartsWith('numpy-')) { return 'betterbench' }
    return 'python'
  }
  if ($p.StartsWith('runtime/python/')) { return 'python' }
  if ($p.StartsWith('tools/upi/')) { return 'upi' }
  if ($p.StartsWith('tools/goose/')) { return 'goose' }
  if ($p -cin @('share/doc/radiance/third_party/ffmpeg.LICENSE.txt',
                'share/doc/radiance/third_party/ffmpeg.SOURCE') -or
      $p -match '^bin/(avcodec|avformat|avutil|swresample|swscale)-[0-9]+\.dll$') { return 'ffmpeg' }
  $plugin = $script:pluginOwners[$p]
  if (-not $plugin) { $plugin = $script:combinedOwners[$p] }
  if ($plugin -and (-not $Legacy -or $plugin -eq 'ktq')) { return $plugin }
  foreach ($family in 'opencast', 'looper', 'qwen4', 'ernie55', 'mesh', 'tp4lab') {
    if ($p.StartsWith("share/radiance-$family/")) { return $family }
  }
  return 'engine'
}
function UpdContentHash([string[]]$paths, $files) {
  $ordered = [string[]]$paths; [Array]::Sort($ordered, [StringComparer]::Ordinal)
  $sha = [Security.Cryptography.SHA256]::Create(); $ms = New-Object IO.MemoryStream
  $noBom = New-Object Text.UTF8Encoding($false)
  try {
    foreach ($p in $ordered) {
      $b = $noBom.GetBytes($p); [void]$ms.Write($b, 0, $b.Length); $ms.WriteByte(0)
      $b = [Text.Encoding]::ASCII.GetBytes([string]$files[$p]); [void]$ms.Write($b, 0, $b.Length); $ms.WriteByte(0)
    }
    return ([BitConverter]::ToString($sha.ComputeHash($ms.ToArray())) -replace '-', '').ToLowerInvariant()
  } finally { $ms.Dispose(); $sha.Dispose() }
}
function UpdComponentsBlock($m, [int]$Schema = 2, [switch]$Legacy) {
  $groups = @{}; $ver = [string]$m.brilliance
  $files = UpdMap $m.files
  foreach ($p in $files.Keys) {
    $cid = UpdOwner ([string]$p) -Legacy:$Legacy
    if (-not $groups.ContainsKey($cid)) { $groups[$cid] = New-Object 'System.Collections.Generic.List[string]' }
    $groups[$cid].Add([string]$p)
  }
  $versions = [ordered]@{ engine=$ver; desktop="$ver-desktop"; updater="$ver-updater"; catalog='1.0.0'; python='3.12.0';
                          ktq='2.14.0-r0.7.17'; betterbench='1.0.0'; ffmpeg='7.1.0'; goose='1.62.0'; upi='0.5.15' }
  if ($Schema -eq 1) { $versions.ktq = '2.14.0-r0.7.15' }
  $abi = [ordered]@{ rad_abi=54; brl_plugin_abi=2 }
  $contracts = [ordered]@{ engine_api=1; catalog_schema=1; abi=$abi }
  $keys = @{ engine=@('engine_api','catalog_schema','abi'); desktop=@('engine_api');
             updater=@('engine_api'); catalog=@('catalog_schema','engine_api'); python=@('engine_api');
             ktq=@('engine_api','abi'); betterbench=@('engine_api');
             ffmpeg=@('engine_api'); goose=@('engine_api'); upi=@('engine_api') }
  $items = [ordered]@{}
  foreach ($cid in ($groups.Keys | Sort-Object)) {
    if (-not $keys.ContainsKey($cid)) {
      $keys[$cid] = @('engine_api', 'abi')
      $versions[$cid] = "$ver-$cid"
    }
    $paths = $groups[$cid].ToArray(); [Array]::Sort($paths, [StringComparer]::Ordinal)
    $req = [ordered]@{}
    if ($cid -ne 'engine') { $req.engine = "==$ver" }
    if ($cid -eq 'betterbench') { $req.python = '==3.12.0' }
    if (-not $Legacy -and $cid -in 'nemosand', 'mesh', 'tp4lab') {
      $req.nemochonk = "==$ver-nemochonk"
      if ($cid -eq 'nemosand') { $req.ktq = '==' + $versions.ktq }
    }
    $compat = [ordered]@{}
    foreach ($k in $keys[$cid]) { $compat[$k] = $contracts[$k] }
    $items[$cid] = [ordered]@{ version = $versions[$cid]; requires = $req; compatibility = $compat;
                               paths = @($paths); content = (UpdContentHash $paths $files) }
  }
  $block = [ordered]@{ schema=$Schema; individual_updates=$false; engine_api=1; catalog_schema=1; abi=$abi; items=$items }
  if (-not $Legacy) { $block.providers = [ordered]@{ radiance='engine'; ktq='ktq' } }
  if ($Schema -eq 2) { $block.provider_versions = [ordered]@{radiance='2.14.0'; ktq=$versions.ktq} }
  return $block
}
# Exercise transaction policy with identical file hashes and two reviewed tuples.
$script:priorKtq = {
  param($m)
  $m.components.provider_versions.ktq = '2.14.0-r0.7.15'
  $m.components.items.ktq.version = '2.14.0-r0.7.15'
  $m.components.items.nemosand.requires.ktq = '==2.14.0-r0.7.15'
}
# No-Python fallback for the small fixture inventory. Hash payloads before adding
# any receipts, then let the normal engine component own all the receipts.
function UpdMockProducts([string]$dir, $m) {
  . (Join-Path $win 'libexec\update.ps1')
  $groups = [ordered]@{ server = @(); updater = @() }
  if ($m.edition -ne 'server') { $groups.diagnostics = @(); $groups.desktop = @() }
  foreach ($path in $m.files.Keys) {
    $owner = UpdOwner $path
    if ($owner -eq 'updater') { $groups.updater += $path }
    elseif ($owner -in 'desktop', 'upi', 'goose') { $groups.desktop += $path }
    elseif ($owner -eq 'betterbench' -or $path -match $UpdProductDiagnostics) { $groups.diagnostics += $path }
    else { $groups.server += $path }
  }
  $products = [ordered]@{}
  foreach ($id in $groups.Keys) {
    $name = "components/$id/MANIFEST.json"
    $requires = @{}
    if ($id -eq 'diagnostics') { $requires.server = "==$($m.brilliance)" }
    $products[$id] = [ordered]@{ version = $m.brilliance; requires = $requires; manifest = $name
                               content = (UpdContentHash $groups[$id] $m.files); individual_updates = $false }
    $file = Join-Path $dir $name
    $paths = [string[]]$groups[$id]
    [Array]::Sort($paths, [StringComparer]::Ordinal)
    WriteText $file (Get-UpdProductReceipt $id $m.brilliance $products[$id].content $paths)
    $m.files[$name] = Sha $file
  }
  return $products
}
function UpdWriteComponents([string]$dir, $m, [switch]$Invalid) {
  $mf = Join-Path $dir 'MANIFEST.json'
  $py = ''
  if ($env:RAD_PYTHON3 -and (Test-Path -LiteralPath $env:RAD_PYTHON3 -PathType Leaf)) { $py = $env:RAD_PYTHON3 }
  else { $c = Get-Command python -ErrorAction SilentlyContinue; if ($c) { $py = $c.Source } }
  $helper = Join-Path $dir 'engine\components.py'
  $ok = $false
  # Current staging cannot emit a legacy schema 2 Goose package.
  if ($py -and -not $m.goose_scheduler -and (Test-Path -LiteralPath $helper -PathType Leaf)) {
    $out = & $py -I -B $helper --stage $dir 2>&1
    $ok = ($LASTEXITCODE -eq 0)
    if (-not $ok) { throw "components.py --stage failed for $dir : $($out -join "`n")" }
  }
  if (-not $ok) {
    $products = UpdMockProducts $dir $m
    $m.components = UpdComponentsBlock $m
    $m.components.products = $products
    [IO.File]::WriteAllText($mf, ($m | ConvertTo-Json -Depth 8), $utf8)
  }
  if ($Invalid) {
    $bad = ReadJson $mf
    $bad.components.providers.ktq = 'engine'
    [IO.File]::WriteAllText($mf, ($bad | ConvertTo-Json -Depth 8), $utf8)
  }
}
function UpdMap($x) {
  if ($x -is [Collections.IDictionary]) { return $x }
  $d = [ordered]@{}; foreach ($p in $x.PSObject.Properties) { $d[$p.Name] = $p.Value }; return $d
}
function UpdSameFiles($a, $b) {
  $a = UpdMap $a; $b = UpdMap $b
  if ($a.Count -ne $b.Count) { return $false }
  foreach ($k in $a.Keys) { if (-not $b.Contains($k) -or $b[$k] -ne $a[$k]) { return $false } }
  return $true
}
function UpdManagedDiff([string]$dir, $m) {
  $bad = @(); $files = UpdMap $m.files
  foreach ($k in $files.Keys) {
    $p = Join-Path $dir ([string]$k -replace '/', '\')
    if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { $bad += "missing $k" }
    elseif ((Sha $p) -ne $files[$k]) { $bad += "corrupt $k" }
  }
  return $bad
}
function UpdRelFiles([string]$dir) {
  return @(Get-ChildItem -LiteralPath $dir -Recurse -Force -File | ForEach-Object { $_.FullName.Substring($dir.Length + 1).Replace('\', '/') } | Sort-Object)
}

$base = $env:RAD_TEST_TMPDIR
if (-not $base) { $base = [IO.Path]::GetTempPath() }
$tmp = Join-Path $base ("brl-update-test-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory $tmp | Out-Null
$rel = Join-Path $tmp 'releases'
New-Item -ItemType Directory $rel | Out-Null
$api = Join-Path $rel 'releases.json'
$saved = @{}
foreach ($k in 'BRILLIANCE_UPDATE_API', 'BRILLIANCE_UPDATE_TEST_PROCS', 'BRILLIANCE_NO_UPDATE_CHECK', 'LOCALAPPDATA') { $saved[$k] = [Environment]::GetEnvironmentVariable($k) }
$env:BRILLIANCE_UPDATE_API = ([Uri]$api).AbsoluteUri
$env:BRILLIANCE_UPDATE_TEST_PROCS = 'none'
. (Join-Path $PSScriptRoot 'serve_fixture.ps1')
$env:BRL_FIXTURE_PYTHON = Get-ServePython
$env:BRL_FIXTURE_WIN = $win
$env:BRILLIANCE_NO_UPDATE_CHECK = $null
$env:LOCALAPPDATA = Join-Path $tmp 'localappdata'
New-Item -ItemType Directory $env:LOCALAPPDATA | Out-Null
$tar = Join-Path $env:SystemRoot 'System32\tar.exe'

# A package folder of version $ver: what -Update checks for, and the scripts under test.
$script:rankModules = @('service','diagnostics') |
  ForEach-Object { "bin/brl_$_.dll" }
function New-Package([string]$dir, [string]$ver, [switch]$MissingScheduler, [string]$Variant = '',
                     [switch]$BundledAcp, [string[]]$OmitFiles = @(), [switch]$WithLegacyCli, [switch]$EmptyStub,
                     [switch]$Components, [switch]$BadComponents, [switch]$Combined, [switch]$Retired,
                     [string]$Edition = '', [switch]$SplitEngine) {
  $server = $Edition -ceq 'server'
  if ($server) { $Components = $true; $MissingScheduler = $true }
  $useUpi = $Components -and -not ($server -or $Combined -or $BundledAcp)
  if ($useUpi -and -not $Edition) { $Edition = 'full' }
  # Keep both copies of the Goose repair fixture byte-identical when only
  # the downloaded one has an explicit edition.
  $brt = -not $Variant -and ($Edition -or ($Components -and $BundledAcp) -or $ver -eq '2026.12.13')
  $OmitFiles = @($OmitFiles | ForEach-Object { ([string]$_).Replace('\', '/') })
  WriteText (Join-Path $dir 'bin\radiance.exe') "stub radiance $ver"
  WriteText (Join-Path $dir 'bin\amdhip64_7.dll') "stub runtime $ver"
  WriteText (Join-Path $dir 'profiles\alpha.yaml') "# alpha $ver`nserver:`n  port: 8000`n"
  if ($OmitFiles -notcontains 'profiles/beta.yaml') { WriteText (Join-Path $dir 'profiles\beta.yaml') "# beta $ver`n" }
  WriteText (Join-Path $dir 'share\radiance\kernels\k.txt') "kernels $ver"
  if (-not $Components) { WriteText (Join-Path $dir 'share\radiance-looper\kernels\loopk.dll') "looper plugin $ver" }
  if ($Retired) { WriteText (Join-Path $dir 'share\radiance-q4g\kernels\q4g_kernels.dll') "q4g plugin $ver" }
  WriteText (Join-Path $dir 'tools\stop-server.ps1') "# stop-server $ver"
  WriteText (Join-Path $dir 'tools\serve-bg.ps1') "# serve-bg $ver"
  WriteText (Join-Path $dir 'runtime\python\python.exe') "python stub $ver"
  if (-not $server) { WriteText (Join-Path $dir 'Brilliance Desktop.exe') "desktop launcher $ver" }
  WriteText (Join-Path $dir 'Brilliance Server.cmd') "@echo off`r`nrem launcher $ver`r`n"
  if ($OmitFiles -notcontains 'Updater.exe') {
    if ($script:updaterExe) { Copy-Item $script:updaterExe (Join-Path $dir 'Updater.exe') }
    else { WriteText (Join-Path $dir 'Updater.exe') "updater stub $ver" }
  }
  WriteText (Join-Path $dir 'PREVIEW.md') "# Preview $ver"
  if ([version]($ver -split '-')[0] -ge [version]'0.4.3' -and -not $MissingScheduler -and -not $useUpi) {
    foreach ($file in 'dashboard/goose_runtime_contract.py', 'dashboard/goose_scheduler_runtime.py', 'dashboard/goose_scheduler_relay.py',
                       'tools/goose/goose.exe', 'tools/goose/LICENSE.txt', 'tools/goose/msvcp140.dll',
                       'tools/goose/vcruntime140.dll', 'tools/goose/vcruntime140_1.dll') {
      if ($OmitFiles -notcontains $file) { WriteText (Join-Path $dir $file) "stub $file $ver" }
    }
  }
  if ($BundledAcp -and -not $MissingScheduler) {
    foreach ($name in 'dashboard/goose_cron.py', 'dashboard/goose_schedule_store.py', 'dashboard/goose_scheduled_run.py',
                      'dashboard/goose_native_mcp.py', 'dashboard/goose_memory.py', 'dashboard/goose_tutorial.py',
                      'tools/goose/goose-acp.exe') {
      if ($OmitFiles -notcontains $name) { WriteText (Join-Path $dir $name) "stub $name $ver" }
    }
    if ($WithLegacyCli) { WriteText (Join-Path $dir 'dashboard/goose_cli.py') '# removed CLI installer' }
    if ($EmptyStub) { WriteText (Join-Path $dir 'tools/goose/goose.exe') '' }
  }
  # Reproduce a pre-Python entry point for the independent recovery matrix.
  # The two CPU previews use the test interpreter since runtime/python is a stub.
  $shim = [IO.File]::ReadAllText((Join-Path $win 'serve.ps1')).Split([string[]]@('# Preserve typed arrays'), [StringSplitOptions]::None)[0]
  WriteText (Join-Path $dir 'serve.ps1') ($shim + @'
if ($Update) {
  if ($PSBoundParameters.Keys | Where-Object { $_ -notin 'Update','Rollback','Prerelease','Channel','WhatIf' }) { throw '-Update takes only update options' }
  & "$PSScriptRoot\libexec\brilliance\update.ps1" -PackageDir $PSScriptRoot -Rollback:$Rollback -Prerelease:$Prerelease -Channel $Channel -WhatIf:$WhatIf
  exit $LASTEXITCODE
}
if ($Rollback -or $Prerelease) { throw '-Rollback and -Prerelease go with -Update' }
if (-not ($Cpu -and $WhatIf)) { throw 'Only CPU previews are expected in the recovery fixture.' }
& $env:BRL_FIXTURE_PYTHON -I -B -c 'import sys,pathlib; sys.path.insert(0,sys.argv[1]); from engine import serve; sys.exit(serve.main(pathlib.Path(sys.argv[2]),sys.argv[3:]))' $env:BRL_FIXTURE_WIN $PSScriptRoot $Profile -Cpu -WhatIf
exit $LASTEXITCODE
'@)
  [void][IO.Directory]::CreateDirectory((Join-Path $dir 'libexec\brilliance'))
  Copy-Item (Join-Path $win 'libexec\update.ps1') (Join-Path $dir 'libexec\brilliance\update.ps1')
  Copy-Item (Join-Path $win 'libexec\settings.ps1') (Join-Path $dir 'libexec\brilliance\settings.ps1')
  Copy-Item (Join-Path $win 'cmake\package.tsv') (Join-Path $dir 'libexec\brilliance')
  if ($Components) {
    foreach ($name in $script:pluginOwners.Keys) {
      if ($server -and $name -eq 'share/radiance/quantizers/libquant.dll') { continue }
      if ($Variant -eq 'cpu' -and $script:gpuOnly[$name]) { continue }
      if ($Combined -and $script:combinedPaths[$name]) { $name = $script:combinedPaths[$name] }
      WriteText (Join-Path $dir $name) "stub $name $ver"
    }
    $payload = @('engine/model_plugins.py', 'engine/model_header.py', 'engine/ktq_packs.py',
                 'profiles/catalog.json', 'libexec/brilliance/model-catalog.json',
                 'share/doc/radiance/third_party/ffmpeg.LICENSE.txt', 'bin/avcodec-62.dll')
    if ($server -or $useUpi) { $payload += 'libexec/brilliance/verified-models.json' }
    if ($server) {
      $payload += @('README.txt', 'tools/support-report.ps1', 'libexec/brilliance/support-v1.json')
    } else {
      $payload += @('dashboard/dashboard.py', 'share/doc/radiance/third_party/betterbench.LICENSE',
                    'runtime/python/Lib/site-packages/betterbench/__init__.py')
      if ($useUpi) { $payload += 'tools/upi/upi.exe', 'tools/upi/LICENSE.txt' }
      elseif ($Combined) { $payload += 'tools/goose/goose-acp.exe' }
    }
    foreach ($name in $payload) {
      WriteText (Join-Path $dir $name) "stub $name $ver`n"
    }
    $helper = Join-Path $win 'engine\components.py'
    if (Test-Path -LiteralPath $helper -PathType Leaf) { Copy-Item $helper (Join-Path $dir 'engine\components.py') }
  }
  if ($ver -eq '2026.12.13') {
    WriteText (Join-Path $dir 'dashboard/goose_cli.py') '# optional CLI installer'
    foreach ($name in 'dashboard/goose_cron.py', 'dashboard/goose_schedule_store.py', 'dashboard/goose_scheduled_run.py',
                      'tools/goose/goose-acp.exe') {
      WriteText (Join-Path $dir $name) "stub $name $ver"
    }
  }
  if ($SplitEngine) {
    foreach ($rel in (@('bin/brl_engine.dll') + $script:rankModules)) {
      WriteText (Join-Path $dir $rel) "stub $rel $ver"
      if (-not $server) { WriteText (Join-Path $dir ($rel -replace '\.dll$', '.map')) "map $rel $ver" }
    }
    if (-not $server) { WriteText "$dir\bin\radiance.map" "map radiance $ver" }
  }
  if ($brt) {
    WriteText "$dir\runtime\brt\radiance.exe" "stub supervisor $ver"
    WriteText "$dir\libexec\brilliance\native-local.yaml" "stub local $ver"
    if ($Edition -and -not $Components) { WriteText "$dir\engine\model_plugins.py" '# engine plugins' }
    if (-not $server) { WriteText "$dir\dashboard\model_plugins.py" '# dashboard plugins' }
    if ($Components) { Copy-Item "$dir\bin\avcodec-62.dll" "$dir\runtime\brt" }
  }
  $files = [ordered]@{}
  foreach ($f in (Get-ChildItem -LiteralPath $dir -Recurse -File | Sort-Object FullName)) {
    $files[$f.FullName.Substring($dir.Length + 1).Replace('\', '/')] = Sha $f.FullName
  }
  $suffix = if ($Variant) { "-$Variant" } elseif ($Edition) { "-$Edition" } else { '' }
  $m = [ordered]@{ package = "Brilliance-$ver-abcdef1-win64$suffix"; brilliance = $ver; files = $files }
  if ($SplitEngine) { $m.developer_inputs = $true }
  if ($Edition) { $m.edition = $Edition }
  if ($useUpi) { $m.upi = [ordered]@{ version = '0.5.15'; sha256 = $files.'tools/upi/upi.exe' } }
  if ($server -or $ver -match '^2027\.(05|06)\.') {
    # -Repair pins to the exact installed source_commit and requires it to start with the
    # 7-hex source id in the release asset name.
    $m.source_commit = 'abcdef1' + ('a' * 33)
    $m.source_dirty = $false
  } elseif ($brt) {
    $m.source_commit = 'a' * 40
  }
  if ($ver -eq '2026.12.13') {
    $m.goose_scheduler = @{runtime='native-acp'; delivery='optional'; launcher_sha256=$files.'tools/goose/goose.exe'; executable_sha256='b' * 64}
  }
  if ($brt) {
    $m.brilliance_runtime = @{schema=2; mode='integrated'; device='brt-hip'; supervisor='runtime/brt/radiance.exe';
                              rank='bin/radiance.exe'; source_commit=$m.source_commit}
    if ($SplitEngine) {
      $m.brilliance_runtime.schema = 4
      $m.brilliance_runtime.engine = 'bin/brl_engine.dll'
      $m.brilliance_runtime.modules = $script:rankModules
    }
  }
  if ($BundledAcp -and -not $MissingScheduler) {
    $m.goose_scheduler = @{runtime='native-acp'; delivery='bundled-acp'; launcher_sha256=$files.'tools/goose/goose.exe'}
  }
  if ($Variant) { $m.Insert(1, 'variant', $Variant) }
  if ($Components) {
    $m.upstream = 'radiance v2.14.0 9de96b5faed138c869a36611e8f269d229454c4c'
    $m.toolchain = [ordered]@{ archives = [ordered]@{ 'cpython-3.12.0+20250101-x86_64-pc-windows-msvc.zip' = ('a' * 64) } }
    $m.toolchain.gpu_targets = @()
    if ($Variant -ne 'cpu') { $m.toolchain.gpu_targets = @('gfx1201', 'gfx1200') }
    if (-not $server) { $m.betterbench = [ordered]@{ version = '1.0.0' } }
    $m.ffmpeg = [ordered]@{ archive = 'ffmpeg-7.1.0-win64.zip' }
  }
  if ($Combined) { $m.components = UpdComponentsBlock $m -Schema 1 }
  [IO.File]::WriteAllText((Join-Path $dir 'MANIFEST.json'), ($m | ConvertTo-Json -Depth 8), $utf8)
  if ($Components -and -not $Combined) { UpdWriteComponents $dir $m -Invalid:$BadComponents }
}
# A release: its ZIP and .sha256 in releases\, and its entry for the release list.
# -BadSha: the .sha256 names another hash; -NoSha: none published; -ClaimVer: the package inside says
# another version. -Variant: the variant package's asset (...-win64-<variant>.zip); -AddAsset: added to the
# release already listed for that version; -InsideVariant: the variant the package inside claims, when
# it differs from its asset's name ('none' for the normal package).
$script:releases = @()
$script:stagedAssets = @{}
function Add-Release([string]$ver, [switch]$Pre, [switch]$BadSha, [switch]$NoSha, [string]$ClaimVer = '',
                     [string]$Tag = '', [switch]$MissingScheduler, [string]$Variant = '', [switch]$AddAsset,
                     [string]$InsideVariant = '', [switch]$BundledAcp, [string[]]$OmitFiles = @(), [switch]$WithLegacyCli, [switch]$EmptyStub,
                     [switch]$Components, [switch]$BadComponents, [switch]$Retired,
                     [string]$Edition = 'full', [string]$InsideEdition = '', [string]$InjectPath = '',
                     [switch]$Bootstrap, [scriptblock]$MutateManifest, [switch]$SplitEngine) {
  $suffix = if ($Bootstrap) { '' } elseif ($Variant) { "-$Variant" } else { "-$Edition" }
  $name = "Brilliance-$ver-abcdef1-win64$suffix.zip"
  if ($Bootstrap) { $Edition = '' }
  if (-not $InsideEdition) { $InsideEdition = $Edition }
  $stage = Join-Path $tmp "stage-$ver-$([Guid]::NewGuid().ToString('N').Substring(0, 6))"
  $inside = $(if ($InsideVariant -eq 'none') { '' } elseif ($InsideVariant) { $InsideVariant } else { $Variant })
  New-Package $stage $(if ($ClaimVer) { $ClaimVer } else { $ver }) -MissingScheduler:$MissingScheduler -Variant $inside `
              -BundledAcp:$BundledAcp -OmitFiles $OmitFiles -WithLegacyCli:$WithLegacyCli -EmptyStub:$EmptyStub `
              -Components:$Components -BadComponents:$BadComponents -Retired:$Retired -Edition $InsideEdition -SplitEngine:$SplitEngine
  if ($Bootstrap -or $MutateManifest) {
    $m = ReadJson "$stage\MANIFEST.json"
    if ($Bootstrap) { $m | Add-Member -NotePropertyName handoff -NotePropertyValue 'legacy-to-full' }
    if ($MutateManifest) { & $MutateManifest $m $stage }
    WriteText "$stage\MANIFEST.json" ($m | ConvertTo-Json -Depth 8)
  }
  if ($InjectPath) {
    # Give even the forbidden file valid hashes and component ownership.
    $file = Join-Path $stage $InjectPath
    WriteText $file 'unexpected payload'
    $m = ReadJson "$stage\MANIFEST.json"
    $m.files | Add-Member -NotePropertyName $InjectPath -NotePropertyValue (Sha $file)
    $m.components = UpdComponentsBlock $m
    WriteText "$stage\MANIFEST.json" ($m | ConvertTo-Json -Depth 8)
  }
  $script:stagedAssets[$name] = $stage
  $sub = Join-Path $rel ([Guid]::NewGuid().ToString('N').Substring(0, 6))
  New-Item -ItemType Directory $sub | Out-Null
  $zip = Join-Path $sub $name
  $top = @(Get-ChildItem -LiteralPath $stage | ForEach-Object { $_.Name })
  & $tar -a -c -f $zip -C $stage @top
  if ($LASTEXITCODE -ne 0) { throw "tar failed for $ver" }
  $h = Sha $zip
  if ($BadSha) { $h = ('0' * 64) }
  $assets = @([ordered]@{ name = $name; size = (Get-Item $zip).Length; browser_download_url = ([Uri]$zip).AbsoluteUri; digest = "sha256:$h" })
  if (-not $NoSha) {
    [IO.File]::WriteAllText("$zip.sha256", "$h  $name`n", $utf8)
    $assets += [ordered]@{ name = "$name.sha256"; size = 100; browser_download_url = ([Uri]"$zip.sha256").AbsoluteUri }
  }
  $prior = @($script:releases | Where-Object { $_.tag_name -eq "v$ver" })
  if ($AddAsset -and $prior.Count) { $assets = @($prior[0].assets) + $assets }
  $script:releases = @($script:releases | Where-Object { $_.tag_name -ne "v$ver" })
  $script:releases += [ordered]@{ tag_name = $(if ($Tag) { $Tag } else { "v$ver" }); draft = $false; prerelease = [bool]$Pre
                                  html_url = "https://github.com/adamczhang/Brilliance/releases/tag/v$ver"; assets = $assets }
  Save-Releases
}
function Save-Releases { [IO.File]::WriteAllText($api, (ConvertTo-Json @($script:releases) -Depth 6), $utf8) }
function Remove-Release([string]$ver) { $script:releases = @($script:releases | Where-Object { $_.tag_name -ne "v$ver" }); Save-Releases }

function Run([string]$script, [string[]]$a) {
  $ErrorActionPreference = 'Continue'
  $o = & powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $script @a 2>&1 | ForEach-Object { "$_" }
  $rc = $LASTEXITCODE
  $ErrorActionPreference = 'Stop'
  return [pscustomobject]@{ Out = ($o -join "`n"); Rc = $rc }
}
function Upd([string]$pkg, [string[]]$a) { Run (Join-Path $win 'libexec\update.ps1') (@('-PackageDir', $pkg) + $a) }
# Run the mutation matrix in one scope, including the updater's generated policy
# and provider lookup initialization, without dispatching its command line.
function Check-UpdProductContracts([string]$fullJson, [string]$serverJson) {
  . (Join-Path $win 'libexec\update.ps1')
  Check ($UpdEdition -ceq 'full' -and $UpdSuffix -ceq '-full' -and -not $UpdVariant) 'library defaults to Full without dispatch'
  $legacy = [pscustomobject]@{ files = [pscustomobject]@{ 'share/radiance/kernels/ktqi.dll' = 'a' * 64 } }
  Check (@(Test-UpdComponents $legacy).Count -eq 0) 'pre-contract Full can keep its combined provider home'
  foreach ($path in 'share/radiance-ktq/kernels/ktqi.dll', 'SHARE\Radiance-KTQ\extra.txt') {
    $legacy.files | Add-Member -NotePropertyName $path -NotePropertyValue ('b' * 64)
    $bad = @(Test-UpdComponents $legacy)
    Check ($bad.Count -eq 1 -and $bad[0] -match 'isolated provider homes require') "pre-contract Full rejects $path"
    $legacy.files.PSObject.Properties.Remove($path)
  }
  $cases = [ordered]@{
    'orphan receipts' = { $m.PSObject.Properties.Remove('components') }
    'missing products' = { $m.components.PSObject.Properties.Remove('products') }
    'null products' = { $m.components.products = $null }
    'wrong products case' = {
      $m.components.PSObject.Properties.Remove('products')
      $m.components | Add-Member -NotePropertyName Products -NotePropertyValue $products
    }
    'missing product' = { $products.PSObject.Properties.Remove('desktop') }
    'unknown product' = { $products | Add-Member -NotePropertyName extra -NotePropertyValue $products.server }
    'wrong id case' = {
      $entry = $products.server
      $products.PSObject.Properties.Remove('server')
      $products | Add-Member -NotePropertyName Server -NotePropertyValue $entry
    }
    'wrong field case' = {
      $products.server.PSObject.Properties.Remove('version')
      $products.server | Add-Member -NotePropertyName Version -NotePropertyValue $m.brilliance
    }
    'extra field' = { $products.desktop | Add-Member -NotePropertyName paths -NotePropertyValue @('dashboard/dashboard.py') }
    'version' = { $products.server.version = '0.0.0' }
    'array version' = { $products.server.version = @($m.brilliance) }
    'disabled as integer' = { $products.server.individual_updates = 0 }
    'updates enabled' = { $products.updater.individual_updates = $true }
    'missing requires' = { $products.desktop.PSObject.Properties.Remove('requires') }
    'array requires' = { $products.desktop.requires = @() }
    'unexpected pin' = { $products.updater.requires = $products.diagnostics.requires }
    'wrong server pin' = { $products.diagnostics.requires.server = '==0.0.0' }
    'wrong dependency case' = { $products.diagnostics.requires = [pscustomobject]@{ Server = "==$($m.brilliance)" } }
    'wrong content' = { $products.server.content = $products.updater.content }
    'array content' = { $products.desktop.content = @($products.desktop.content) }
    'wrong manifest' = { $products.updater.manifest = $products.desktop.manifest }
    'wrong manifest case' = { $products.desktop.manifest = 'components/desktop/manifest.json' }
  }
  foreach ($case in $cases.Keys) {
    $m = ConvertFrom-Json $fullJson
    $products = $m.components.products
    & ($cases[$case])
    $bad = @(Test-UpdComponents $m)
    Check ($bad.Count -eq 1 -and $bad[0] -match 'product') "Full rejects $case through product validation: $bad"
  }
  $upiCases = [ordered]@{
    'missing provenance' = { $m.PSObject.Properties.Remove('upi') }
    'null provenance' = { $m.upi = $null }
    'wrong version' = { $m.upi.version = '0.5.16' }
    'wrong digest' = { $m.upi.sha256 = $m.files.'serve.ps1' }
    'array digest' = { $m.upi.sha256 = @($m.upi.sha256) }
    'extra key' = { $m.upi | Add-Member -NotePropertyName extra -NotePropertyValue 'x' }
    'mixed provenance' = { $m | Add-Member -NotePropertyName goose_scheduler -NotePropertyValue $null }
    'mixed dashboard' = { $m.files | Add-Member -NotePropertyName 'dashboard/goose.js' -NotePropertyValue $m.files.'serve.ps1' }
    'mixed tools' = { $m.files | Add-Member -NotePropertyName 'tools/Goose/goose.exe' -NotePropertyValue $m.files.'serve.ps1' }
    'component version' = { $m.components.items.upi.version = '0.5.16' }
  }
  foreach ($case in $upiCases.Keys) {
    $m = ConvertFrom-Json $fullJson
    & ($upiCases[$case])
    $bad = @(Test-UpdComponents $m)
    Check (($bad -join ' ') -match 'upi') "Full rejects $case through upi validation: $bad"
  }
  foreach ($missing in 'tools/upi/upi.exe', 'tools/upi/LICENSE.txt', 'libexec/brilliance/verified-models.json') {
    $m = ConvertFrom-Json $fullJson
    $m.files = UpdMap $m.files
    foreach ($product in $m.components.products.PSObject.Properties) { $m.files.Remove($product.Value.manifest) }
    $m.files.Remove($missing)
    $m.components = UpdComponentsBlock $m
    $bad = @(Test-UpdComponents (ConvertFrom-Json ($m | ConvertTo-Json -Depth 8)))
    Check (($bad -join ' ') -match 'upi|verified-models') "Full rejects missing $missing even after rehash: $bad"
  }
  foreach ($edition in 'full', 'server') {
    $UpdEdition = $edition
    $UpdSuffix = "-$edition"
    $json = if ($edition -eq 'full') { $fullJson } else { $serverJson }
    $m = ConvertFrom-Json $json
    Check (@(Test-UpdComponents $m).Count -eq 0) "$edition accepts its product inventory"
    # A consistent internal inventory must not legitimize an unrelated receipt.
    $products = $m.components.products
    $m.files = UpdMap $m.files
    $m.files[$products.updater.manifest] = $m.files[$products.server.manifest]
    $m.components = UpdComponentsBlock $m
    $m.components.products = $products
    $bad = @(Test-UpdComponents (ConvertFrom-Json ($m | ConvertTo-Json -Depth 8)))
    Check ($bad.Count -eq 1 -and $bad[0] -match 'stale product receipt') "$edition rejects rehashed wrong receipt: $bad"
    foreach ($fault in 'missing runtime', 'extra runtime DLL', 'provider in profiles', 'incomplete manager') {
      $m = ConvertFrom-Json $json
      $m.files = UpdMap $m.files
      foreach ($product in $m.components.products.PSObject.Properties) { $m.files.Remove($product.Value.manifest) }
      switch ($fault) {
        'missing runtime' {
          $m.PSObject.Properties.Remove('brilliance_runtime')
          foreach ($path in @($m.files.Keys -like 'runtime/brt/*')) { $m.files.Remove($path) }
          $reason = 'invalid Brilliance Runtime identity'
        }
        'extra runtime DLL' {
          $m.files['runtime/brt/extra.dll'] = $m.files['bin/avcodec-62.dll']
          $reason = 'unexpected runtime file'
        }
        'incomplete manager' {
          $m.files['engine/manage.py'] = $m.files['engine/model_plugins.py']
          $reason = 'missing Server product entry point'
        }
        'provider in profiles' {
          $m.files['profiles/ktqi.dll'] = $m.files['share/radiance-ktq/kernels/ktqi.dll']
          $reason = 'invalid provider path for schema 2'
        }
      }
      $products = UpdMockProducts (Join-Path $tmp "rehashed-$edition") $m
      $m.components = UpdComponentsBlock $m
      $m.components.products = $products
      $bad = @(Test-UpdComponents (ConvertFrom-Json ($m | ConvertTo-Json -Depth 8)))
      Check ($bad.Count -eq 1 -and $bad[0] -match $reason) "$edition refuses $fault after rehash: $bad"
    }
    $m = ConvertFrom-Json $json
    $cpuSuffix = if ($edition -eq 'server') { '-server-cpu' } else { '-cpu' }
    $cpu = [pscustomobject]@{ edition = $edition; package = "Brilliance-2027.06.11-abcdef1-win64$cpuSuffix" }
    Check ((Get-UpdSuffix $cpu) -ceq $cpuSuffix -and (Test-UpdIdentity $cpu) -match 'CPU target') "$edition keeps local CPU packages separate"
    $UpdSuffix = $cpuSuffix
    Check (-not (Test-UpdIdentity $cpu)) "$edition accepts its CPU package without a legacy variant field"
    $UpdSuffix = "-$edition"
    $paths = @('missing', 'User/private.json', 'current.old/bin/a.dll', 'Components/server/MANIFEST.json', 'components/unknown/MANIFEST.json', 'components/server/extra')
    if ($edition -eq 'server') {
      $m.components.products = (ConvertFrom-Json $fullJson).components.products
      $bad = @(Test-UpdComponents $m)
      Check ($bad.Count -eq 1 -and $bad[0] -match 'components\.products') 'Server rejects a Full product list'
      $paths += 'components/desktop/MANIFEST.json', 'bin/rad-info.exe'
    }
    foreach ($path in $paths) {
      $m = ConvertFrom-Json $json
      $products = $m.components.products
      $m.files = UpdMap $m.files
      if ($path -in 'missing', 'Components/server/MANIFEST.json') { $m.files.Remove($products.server.manifest) }
      if ($path -ne 'missing') { $m.files[$path] = $m.files['serve.ps1'] }
      # Keep the internal inventory consistent so it cannot mask a product check.
      $m.components = UpdComponentsBlock $m
      $m.components.products = $products
      $bad = @(Test-UpdComponents (ConvertFrom-Json ($m | ConvertTo-Json -Depth 8)))
      Check ($bad.Count -eq 1 -and $bad[0] -match 'product') "$edition rejects $path even with rehashed engine: $bad"
    }
    $m = ConvertFrom-Json $json
    $m.files = UpdMap $m.files
    foreach ($product in $m.components.products.PSObject.Properties) { $m.files.Remove($product.Value.manifest) }
    if ($edition -eq 'server') {
      $m.files.Remove('libexec/brilliance/verified-models.json')
      $m.files['bin/rad-info.exe'] = $m.files['serve.ps1']
    }
    $m.components = UpdComponentsBlock $m
    $bad = @(Test-UpdComponents (ConvertFrom-Json ($m | ConvertTo-Json -Depth 8)))
    Check ($bad.Count -eq 0) "$edition still accepts a pre-product schema 2 install: $bad"
  }
}
# Run the real Updater.exe from its own location; it inherits this mock feed from the environment.
function Invoke-UpdaterExe([string]$exe, [string[]]$a) {
  $psi = New-Object Diagnostics.ProcessStartInfo
  $psi.FileName = $exe
  $psi.Arguments = ($a -join ' ')
  $psi.WorkingDirectory = Split-Path -Parent $exe
  $psi.UseShellExecute = $false
  $psi.RedirectStandardOutput = $true
  $psi.RedirectStandardError = $true
  $p = [Diagnostics.Process]::Start($psi)
  $so = $p.StandardOutput.ReadToEndAsync()
  $se = $p.StandardError.ReadToEndAsync()
  $p.WaitForExit()
  return [pscustomobject]@{ Out = ($so.Result + "`n" + $se.Result); Rc = $p.ExitCode }
}
# Every file under a folder, relative, with its hash (links not entered): a picture to compare.
function Snapshot([string]$dir) {
  $out = @()
  foreach ($f in (Get-ChildItem -LiteralPath $dir -Recurse -Force -File -ErrorAction SilentlyContinue)) { $out += "$($f.FullName.Substring($dir.Length + 1))=$(Sha $f.FullName)" }
  return (($out | Sort-Object) -join "`n")
}

# One focused check over the shared Full/Server runtime fixtures, invoking
# update.ps1's independent validator functions on every positive and negative case.
function Check-UpdSharedRuntimeFixtures([string]$root) {
  . (Join-Path $win 'libexec\update.ps1')
  Check ('bin/radiance.map' -match $UpdProductDiagnostics) 'Diagnostics owns the launcher map'
  foreach ($rel in (@('bin/brl_engine.dll') + $script:rankModules)) {
    Check (($rel -replace '\.dll$', '.map') -match $UpdProductDiagnostics -and
           $rel -notmatch $UpdProductDiagnostics) "Diagnostics owns the map and Server keeps $rel"
  }
  Install-RuntimeFixtures $root
  $index = ReadJson (Join-Path $root 'index.json')
  foreach ($edition in 'full','server') {
    foreach ($mutation in 'pass','module_order','module_hash_collision','missing_module','supervisor_copy','extra_module','wrong_maps') {
      Check ($null -ne $index.PSObject.Properties["$edition-$mutation"]) "$edition includes the $mutation fixture"
    }
  }
  foreach ($case in $index.PSObject.Properties.Name) {
    $row = $index.$case
    $UpdEdition = $row.edition
    $UpdSuffix = "-$UpdEdition"
    $stage = Join-Path $root $case
    $m = ReadJson (Join-Path $stage 'MANIFEST.json')
    $errors = @(Test-UpdRuntime $m) + @(Test-UpdRuntimeTree $stage $m)
    Check (($errors -join ', ') -ceq $row.updater) "shared runtime fixture $case expected '$($row.updater)', got '$errors'"
    if ($case -notlike '*-pass') { continue }
    $mutations = [ordered]@{
      'missing engine field' = { $rt.PSObject.Properties.Remove('engine') }
      'wrong engine path' = { $rt.engine = 'bin/BRL_ENGINE.dll' }
      'extra key' = { $rt | Add-Member -NotePropertyName extra -NotePropertyValue 1 }
      'missing engine file' = { $m.files.PSObject.Properties.Remove($rt.engine) }
      'missing modules field' = { $rt.PSObject.Properties.Remove('modules') }
      'scalar modules field' = { $rt.modules = $rt.modules[0] }
      'short modules array' = { $rt.modules = @($rt.modules[0]) }
      'extra module entry' = { $rt.modules += $rt.engine }
      'duplicate module entry' = { $rt.modules[0] = $rt.modules[1] }
      'wrong module case' = { $rt.modules[0] = 'bin/BRL_SERVICE.dll' }
      'nested module array' = { $rt.modules[0] = @($rt.modules[0]) }
      'module matches engine' = { $m.files.'bin/brl_service.dll' = $m.files.'bin/brl_engine.dll' }
      'module matches module' = { $m.files.'bin/brl_diagnostics.dll' = $m.files.'bin/brl_service.dll'.ToUpperInvariant() }
      'module matches supervisor' = { $m.files.'bin/brl_service.dll' = $m.files.'runtime/brt/radiance.exe' }
      'misplaced module' = { $m.files | Add-Member -NotePropertyName 'tools/BRL_DIAGNOSTICS.dll' -NotePropertyValue ('b' * 64) }
      'schema 3 with modules' = { $rt.schema = 3; $rt.PSObject.Properties.Remove('modules') }
      'engine matches rank' = { $m.files.'bin/brl_engine.dll' = $m.files.'bin/radiance.exe'.ToUpperInvariant() }
      'engine matches supervisor' = { $m.files.'bin/brl_engine.dll' = $m.files.'runtime/brt/radiance.exe' }
      'rank matches supervisor' = { $m.files.'bin/radiance.exe' = $m.files.'runtime/brt/radiance.exe' }
      'private engine copy' = {
        $m.files | Add-Member -NotePropertyName 'runtime/brt/brl_engine.dll' -NotePropertyValue $m.files.'bin/brl_engine.dll'
      }
      'schema 2 with engine' = { $rt.schema = 2; $rt.PSObject.Properties.Remove('engine') }
    }
    if ($UpdEdition -eq 'full') {
      $mutations['missing launcher map'] = { $m.files.PSObject.Properties.Remove('bin/radiance.map') }
    }
    foreach ($fault in $mutations.Keys) {
      $m = ReadJson (Join-Path $stage 'MANIFEST.json')
      $rt = $m.brilliance_runtime
      & ($mutations[$fault])
      Check (@(Test-UpdRuntime $m).Count -eq 1) "$case refuses $fault"
    }
    $m = ReadJson (Join-Path $stage 'MANIFEST.json')
    $rt = $m.brilliance_runtime
    foreach ($rel in $rt.modules) {
      $m.files.PSObject.Properties.Remove($rel)
      $m.files.PSObject.Properties.Remove(($rel -replace '\.dll$', '.map'))
    }
    $rt.PSObject.Properties.Remove('modules')
    $rt.schema = 3
    Check (@(Test-UpdRuntime $m).Count -eq 0) "$case accepts historical schema 3"
    Check (@(Test-UpdRuntimeTree $stage $m).Count -eq 1) "$case refuses private files left beside a schema 3 rank"
    $m | Add-Member -NotePropertyName verified_inputs -NotePropertyValue @{}
    Check (@(Test-UpdRuntime $m).Count -eq 1) "$case refuses a current package downgraded to schema 3"

    $m = ReadJson (Join-Path $stage 'MANIFEST.json')
    $UpdSuffix = if ($UpdEdition -eq 'server') { '-server-cpu' } else { '-cpu' }
    $m.package = 'Brilliance-win64' + $UpdSuffix
    $m.PSObject.Properties.Remove('brilliance_runtime')
    foreach ($rel in @($m.files.PSObject.Properties.Name -like 'runtime/brt/*')) { $m.files.PSObject.Properties.Remove($rel) }
    Check (@(Test-UpdRuntime $m).Count -eq 0) "$case accepts split CPU without a supervisor"
    $m.files.'bin/brl_diagnostics.dll' = $m.files.'bin/radiance.exe'
    Check (@(Test-UpdRuntime $m).Count -eq 1) "$case CPU refuses duplicate image hashes"
    $m.files.PSObject.Properties.Remove('bin/brl_diagnostics.dll')
    Check (@(Test-UpdRuntime $m).Count -eq 1) "$case CPU refuses partial modules"
    foreach ($rel in @($m.files.PSObject.Properties.Name -match $UpdPrivateFile)) { $m.files.PSObject.Properties.Remove($rel) }
    Check (@(Test-UpdRuntime $m).Count -eq 0) "$case accepts historical CPU without private DLLs"
    $m | Add-Member -NotePropertyName developer_inputs -NotePropertyValue $true
    Check (@(Test-UpdRuntime $m).Count -eq 1) "$case refuses a current CPU package missing every private DLL"
  }
}

function Test-Upgrade {
  Check-UpdSharedRuntimeFixtures (Join-Path $tmp 'runtime validator fixtures')
  # ============================================================== a fresh unzipped package
  $Root = Join-Path $tmp 'Brilliance 0.4.2 here'
  New-Package $Root '0.4.2'
  Add-Release '0.4.2'
  $r = Run "$Root\serve.ps1" @('-Update')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'Brilliance 0.4.2 is up to date')) "a fresh package with nothing newer is up to date:`n$($r.Out)"
  Check (-not (Test-Path "$Root\versions")) 'up to date creates no versions\'
  $r = Run "$Root\serve.ps1" @('-Update', '-Rollback')
  Check ($r.Rc -eq 1 -and (Has $r.Out 'nothing to roll back to')) "-Rollback before any update is refused:`n$($r.Out)"
  $r = Run "$Root\serve.ps1" @('-Update', '-Bus', '3')
  Check ($r.Rc -ne 0 -and (Has $r.Out '-Update takes only')) "-Update with a start option is refused:`n$($r.Out)"
  $r = Run "$Root\serve.ps1" @('alpha', '-Rollback')
  Check ($r.Rc -ne 0 -and (Has $r.Out 'go with -Update')) "-Rollback without -Update is refused:`n$($r.Out)"
  $r = Run (Join-Path $win 'serve.ps1') @('-Update')
  Check ($r.Rc -eq 1 -and (Has $r.Out 'source checkout')) "a checkout's serve.ps1 -Update is refused:`n$($r.Out)"

  # No retired Dashboard command may fall through to the default whole-package install.
  $baseSnapshot = Snapshot $Root
  foreach ($removed in '-DashboardCheck', '-DashboardStatus', '-DashboardFinish', '-ExpectedUpdate') {
    $r = Upd $Root @($removed)
    Check ($r.Rc -ne 0 -and (Has $r.Out 'NamedParameterNotFound')) "$removed refused before dispatch"
  }
  $r = Run "$Root\serve.ps1" @('-Update', '-ExpectedUpdate', ('0' * 64))
  Check ($r.Rc -ne 0 -and (Has $r.Out 'NamedParameterNotFound') -and (Snapshot $Root) -eq $baseSnapshot) 'retired confirmation cannot invoke an update'

  # The user's own things in the folder.
  WriteText "$Root\profiles\mine.yaml" "# my own profile`n"
  WriteText "$Root\profiles\alpha.yaml" "# alpha, edited by me`n"
  WriteText "$Root\radiance-alpha.log" "a log of mine`n"
  WriteText "$Root\notes\todo.txt" "my notes`n"
  $keep = Join-Path $tmp 'outside target'
  WriteText "$keep\precious.txt" "outside`n"
  New-Item -ItemType Junction -Path "$Root\models-link" -Target $keep | Out-Null
  $before = Snapshot $Root
  $updHash0 = Sha "$Root\Updater.exe"

  # ============================================================== refusals leave everything as it was
  Add-Release '0.4.3' -BadSha
  $r = Run "$Root\serve.ps1" @('-Update')
  Check ($r.Rc -eq 1 -and (Has $r.Out "the release's .sha256 says") -and (Has $r.Out 'nothing was changed')) "a checksum mismatch is refused:`n$($r.Out)"
  Check ((Snapshot $Root) -eq $before -and -not (Test-Path "$Root\versions") -and -not (Test-Path "$Root\.update-tmp")) 'after the mismatch the folder is as it was'
  Add-Release '0.4.3' -NoSha
  $r = Run "$Root\serve.ps1" @('-Update')
  Check ($r.Rc -eq 1 -and (Has $r.Out 'publishes no Brilliance-0.4.3-abcdef1-win64-full.zip.sha256')) "a release without a .sha256 is refused:`n$($r.Out)"
  Add-Release '0.4.3' -ClaimVer '0.4.9'
  $r = Run "$Root\serve.ps1" @('-Update')
  Check ($r.Rc -eq 1 -and (Has $r.Out "MANIFEST.json says version '0.4.9'")) "a package that is not the release's version is refused:`n$($r.Out)"

  Add-Release '0.4.3' -MissingScheduler
  $r = Run "$Root\serve.ps1" @('-Update')
  Check ($r.Rc -eq 1 -and (Has $r.Out 'no tools/goose/goose.exe')) "a new release without its compatibility launcher is refused:`n$($r.Out)"
  Check ((Snapshot $Root) -eq $before -and -not (Test-Path "$Root\versions")) 'after the refusals the folder is as it was'

  Add-Release '0.4.3'
  $r = Run "$Root\serve.ps1" @('-Update', '-WhatIf')
  Check ($r.Rc -eq 0 -and (Has $r.Out '0.4.2 -> 0.4.3') -and (Has $r.Out 'nothing was downloaded or changed') -and (Has $r.Out 'first update')) "-Update -WhatIf says what it would do:`n$($r.Out)"
  Check ((Snapshot $Root) -eq $before) '-WhatIf changes nothing'
  $env:BRILLIANCE_UPDATE_TEST_PROCS = "4242|$Root\bin\radiance.exe"
  $r = Run "$Root\serve.ps1" @('-Update')
  Check ($r.Rc -eq 1 -and (Has $r.Out 'a Brilliance server from this install is running') -and (Has $r.Out 'pid 4242')) "a running server is refused:`n$($r.Out)"
  $env:BRILLIANCE_UPDATE_TEST_PROCS = '4343|?'
  $r = Run "$Root\serve.ps1" @('-Update')
  Check ($r.Rc -eq 1 -and (Has $r.Out 'its path cannot be read')) "a radiance.exe whose path cannot be read is refused:`n$($r.Out)"
  $env:BRILLIANCE_UPDATE_TEST_PROCS = '4444|C:\elsewhere\bin\radiance.exe'
  $r = Run "$Root\serve.ps1" @('-Update', '-WhatIf')
  Check ($r.Rc -eq 0 -and -not (Has $r.Out 'may be from this install')) "a radiance.exe from another install does not count:`n$($r.Out)"
  Check ((Snapshot $Root) -eq $before) 'the refused runs changed nothing'

  # ============================================================== the first update
  $r = Run "$Root\serve.ps1" @('-Update')
  $env:BRILLIANCE_UPDATE_TEST_PROCS = 'none'
  Check ($r.Rc -eq 0 -and (Has $r.Out 'switched to 0.4.3') -and (Has $r.Out 'SHA-256 checked')) "the first update succeeds:`n$($r.Out)"
  Check ((IsLink "$Root\current") -and (LinkTarget "$Root\current") -eq "$Root\versions\0.4.3") 'current is a junction to versions\0.4.3'
  Check ((ReadJson "$Root\versions\0.4.2\MANIFEST.json").brilliance -eq '0.4.2' -and (ReadJson "$Root\versions\0.4.3\MANIFEST.json").brilliance -eq '0.4.3') 'both versions are in versions\'
  Check ((Sha "$Root\versions\0.4.2\bin\radiance.exe") -ne (Sha "$Root\versions\0.4.3\bin\radiance.exe")) 'the two versions are different packages'
  Check ([IO.File]::ReadAllText("$Root\versions\0.4.2\profiles\beta.yaml") -eq "# beta 0.4.2`n") 'the old version is copied whole'
  Check ([IO.File]::ReadAllText("$Root\user\profiles\mine.yaml") -eq "# my own profile`n") 'a profile of the user''s is in user\profiles'
  Check ([IO.File]::ReadAllText("$Root\user\profiles\alpha.yaml") -eq "# alpha, edited by me`n") 'an edited profile is in user\profiles'
  Check ((Has $r.Out 'profiles\alpha.yaml -> user\profiles\alpha.yaml (edited') -and (Has $r.Out 'profiles\mine.yaml -> user\profiles\mine.yaml')) "the moved profiles are named:`n$($r.Out)"
  Check ((Test-Path "$Root\radiance-alpha.log") -and (Test-Path "$Root\notes\todo.txt")) 'the user''s other files stay where they were'
  Check ((IsLink "$Root\models-link") -and (Test-Path "$keep\precious.txt")) 'a junction of the user''s stays, and what it points to survives'
  Check (-not (Test-Path "$Root\profiles") -and -not (Test-Path "$Root\PREVIEW.md") -and -not (Test-Path "$Root\MANIFEST.json")) 'the package''s unchanged files left the root'
  foreach ($d in 'bin', 'tools', 'libexec', 'share') { Check ((IsLink "$Root\$d") -and (Test-Path "$Root\$d")) "$d is a junction into current" }
  Check ([IO.File]::ReadAllText("$Root\bin\radiance.exe") -eq 'stub radiance 0.4.3') 'bin\ reaches the active version'
  Check ((Has ([IO.File]::ReadAllText("$Root\serve.ps1")) 'current\serve.ps1') -and -not (Test-Path "$Root\serve.ps1.yours")) 'serve.ps1 is the forwarder'
  Check ((Test-Path "$Root\Updater.exe") -and (Sha "$Root\Updater.exe") -eq $updHash0) 'in-use root Updater.exe is retained through first conversion'
  Check ((Test-Path "$Root\versions\0.4.2\Updater.exe") -and (Sha "$Root\versions\0.4.2\Updater.exe") -eq $updHash0) 'manifest-required Updater.exe survives first conversion for rollback'
  $st = ReadJson "$Root\update-state.json"
  Check ($st.active -eq '0.4.3' -and $st.previous -eq '0.4.2' -and -not $st.cleanup) "update-state.json: active 0.4.3, previous 0.4.2"
  Check (-not (Test-Path "$Root\.update-tmp") -and -not (Test-Path "$Root\.update.lock")) 'no temporary files are left'

  # Resume cleanup left by an older in-app update, preserving the user's files.
  $st.cleanup = '0.4.2'
  WriteText "$Root\update-state.json" (ConvertTo-Json $st -Compress)
  Copy-Item "$Root\versions\0.4.2\MANIFEST.json" "$Root\MANIFEST.json"
  $r = Run "$Root\serve.ps1" @('-Update', '-WhatIf')
  Check ($r.Rc -eq 0 -and (ReadJson "$Root\update-state.json").cleanup -and (Test-Path "$Root\MANIFEST.json")) 'preview leaves pending cleanup untouched'

  # Through the forwarder: the arguments arrive, and the user's profile is used.
  $r = Run "$Root\serve.ps1" @('-Update')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'Brilliance 0.4.3 is up to date')) "the forwarder runs current\serve.ps1 -Update:`n$($r.Out)"
  Check (-not (ReadJson "$Root\update-state.json").cleanup -and -not (Test-Path "$Root\MANIFEST.json") -and
         (Test-Path "$Root\notes\todo.txt")) 'ordinary update resumes interrupted flat cleanup and retains user files'
  $r = Run "$Root\serve.ps1" @('alpha', '-Cpu', '-WhatIf')
  Check (Has $r.Out "profile alpha is your copy, $Root\user\profiles\alpha.yaml") "the user's alpha shadows the packaged one, and says so:`n$($r.Out)"

  # A running server, by every path to it.
  $alias = Join-Path $tmp 'alias root'
  New-Item -ItemType Junction -Path $alias -Target $Root | Out-Null
  foreach ($case in @(@($Root, "$Root\bin\radiance.exe", 'through R\bin'), @($Root, "$Root\versions\0.4.3\bin\radiance.exe", 'by its real path'),
                      @($Root, "$alias\current\bin\radiance.exe", 'through a junction to the root'), @($alias, "$Root\versions\0.4.3\bin\radiance.exe", 'run from the junction, server by its real path'))) {
    $env:BRILLIANCE_UPDATE_TEST_PROCS = "77|$($case[1])"
    $r = Run "$($case[0])\serve.ps1" @('-Update', '-Rollback')
    Check ($r.Rc -eq 1 -and (Has $r.Out 'is running')) "a server $($case[2]) refuses -Update:`n$($r.Out)"
  }
  $env:BRILLIANCE_UPDATE_TEST_PROCS = 'none'
  Check ((LinkTarget "$Root\current") -eq "$Root\versions\0.4.3") 'the refusals did not switch'

  # ============================================================== the next update, pruning, rollback
  $out = Join-Path $tmp 'linked into a version'
  WriteText "$out\keep.txt" "must survive pruning`n"
  New-Item -ItemType Junction -Path "$Root\versions\0.4.2\a-link" -Target $out | Out-Null
  Add-Release '0.4.4'
  $r = Run "$Root\serve.ps1" @('-Update')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'switched to 0.4.4') -and (Has $r.Out 'removed versions\0.4.2')) "0.4.3 -> 0.4.4, 0.4.2 pruned:`n$($r.Out)"
  Check (-not (Test-Path "$Root\versions\0.4.2") -and (Test-Path "$Root\versions\0.4.3\serve.ps1") -and (Test-Path "$Root\versions\0.4.4\serve.ps1")) 'versions\ keeps the active and the previous'
  Check ((Test-Path "$out\keep.txt")) 'pruning unlinked a junction inside a version and left its target'
  Check ((LinkTarget "$Root\current") -eq "$Root\versions\0.4.4" -and [IO.File]::ReadAllText("$Root\bin\radiance.exe") -eq 'stub radiance 0.4.4') 'current and bin\ are 0.4.4'
  $r = Run "$Root\serve.ps1" @('-Update', '-Rollback')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'switched back to 0.4.3') -and (LinkTarget "$Root\current") -eq "$Root\versions\0.4.3") "-Rollback returns to 0.4.3:`n$($r.Out)"
  Check ((Test-Path "$Root\versions\0.4.4\bin\radiance.exe") -and [IO.File]::ReadAllText("$Root\bin\radiance.exe") -eq 'stub radiance 0.4.3') 'the switch left 0.4.4 whole'
  Check ((Test-Path "$Root\Updater.exe") -and (Sha "$Root\Updater.exe") -eq $updHash0) 'root Updater.exe is retained across rollback'
  $r = Run "$Root\serve.ps1" @('-Update', '-Rollback')
  Check ($r.Rc -eq 0 -and (LinkTarget "$Root\current") -eq "$Root\versions\0.4.4") "-Rollback again returns to 0.4.4:`n$($r.Out)"

  # An interrupted switch: current renamed away, current.new half made. The forwarder still runs
  # the old version; the next -Update puts the switch back as update-state.json says.
  [IO.Directory]::Move("$Root\current", "$Root\current.old")
  New-Item -ItemType Junction -Path "$Root\current.new" -Target "$Root\versions\0.4.3" | Out-Null
  $r = Run "$Root\serve.ps1" @('-Update')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'up to date')) "the forwarder runs through current.old:`n$($r.Out)"
  Check ((IsLink "$Root\current") -and (LinkTarget "$Root\current") -eq "$Root\versions\0.4.4" -and -not (Test-Path "$Root\current.old") -and -not (Test-Path "$Root\current.new")) 'the switch is repaired'
  Check ((Test-Path "$Root\versions\0.4.3\serve.ps1") -and (Test-Path "$Root\versions\0.4.4\serve.ps1")) 'the repair removed links only'

  # ============================================================== -Update from an inactive versions\<old>
  # Active 0.4.3 with inactive 0.4.2 beside it; running 0.4.2's own serve.ps1 -Update must compare
  # against active 0.4.3, keep active 0.4.3 as previous, prune <old> and name 0.4.3 for -Rollback.
  $priorReleases = $script:releases
  try {
    $I = Join-Path $tmp 'inactive update root'
    New-Package $I '0.4.2'
    $script:releases = @(); Add-Release '0.4.3'
    $r = Run "$I\serve.ps1" @('-Update')
    Check ($r.Rc -eq 0 -and (LinkTarget "$I\current") -eq "$I\versions\0.4.3") "setup for inactive update reaches 0.4.3:`n$($r.Out)"
    $script:releases = @(); Add-Release '0.4.4'
    $r = Run "$I\versions\0.4.2\serve.ps1" @('-Update')
    $st = ReadJson "$I\update-state.json"
    Check ($r.Rc -eq 0 -and (LinkTarget "$I\current") -eq "$I\versions\0.4.4") "update from inactive versions\0.4.2 switches to 0.4.4:`n$($r.Out)"
    Check ($st.active -eq '0.4.4' -and $st.previous -eq '0.4.3') "update from inactive keeps true previous active 0.4.3 in state: $($st | ConvertTo-Json -Compress)"
    Check ((Test-Path "$I\versions\0.4.3\serve.ps1") -and -not (Test-Path "$I\versions\0.4.2")) 'prune keeps active and true previous active, removing inactive <old>'
    Check (Has $r.Out '-Update -Rollback returns to 0.4.3.') "update from inactive names the true rollback target:`n$($r.Out)"

    # Already current against active (newer than <old> 0.4.3): no download, no switch, state unchanged.
    $beforeState = [IO.File]::ReadAllText("$I\update-state.json")
    $r = Upd "$I\versions\0.4.3" @()
    Check ($r.Rc -eq 0 -and (Has $r.Out 'Brilliance 0.4.4 is up to date') -and -not (Has $r.Out 'downloading') -and -not (Has $r.Out '0.4.3 is up to date')) "already-current is judged against active 0.4.4, not <old> 0.4.3:`n$($r.Out)"
    Check ((LinkTarget "$I\current") -eq "$I\versions\0.4.4" -and [IO.File]::ReadAllText("$I\update-state.json") -eq $beforeState) 'already-current run from <old> changed nothing'

    # A release older than active 0.4.4 but newer than <old> 0.4.3 (0.4.4-rc.1) would have been a
    # downgrade under the old <old>-based comparison; so would an older stable like 0.4.3.
    $script:releases = @(); Add-Release '0.4.4-rc.1' -Pre
    $r = Upd "$I\versions\0.4.3" @('-Prerelease')
    Check ($r.Rc -eq 0 -and (Has $r.Out 'Brilliance 0.4.4 is up to date') -and -not (Has $r.Out 'downloading') -and (LinkTarget "$I\current") -eq "$I\versions\0.4.4") "pre-release newer than <old> but older than active is not installed as an update from <old>:`n$($r.Out)"
    $script:releases = @(); Add-Release '0.4.3'
    $r = Upd "$I\versions\0.4.3" @()
    Check ($r.Rc -eq 0 -and (Has $r.Out 'Brilliance 0.4.4 is up to date') -and -not (Has $r.Out 'downloading') -and (LinkTarget "$I\current") -eq "$I\versions\0.4.4") "an older release is not installed as an update from <old>:`n$($r.Out)"

    # -WhatIf from <old> names the active version and the previous it would keep, changing nothing.
    Add-Release '0.4.5'
    $before = Snapshot $I
    $r = Upd "$I\versions\0.4.3" @('-WhatIf')
    Check ($r.Rc -eq 0 -and (Has $r.Out 'Brilliance 0.4.4 -> 0.4.5') -and (Has $r.Out 'keep versions\0.4.4 for -Rollback') -and (Snapshot $I) -eq $before) "-WhatIf from <old> compares against active and names active as rollback keep:`n$($r.Out)"

    # And the real rollback target (0.4.3) was kept whole and switches.
    $r = Run "$I\serve.ps1" @('-Update', '-Rollback')
    Check ($r.Rc -eq 0 -and (LinkTarget "$I\current") -eq "$I\versions\0.4.3") "after updating from <old>, -Rollback switches to the true previous active 0.4.3:`n$($r.Out)"
  } finally {
    $script:releases = $priorReleases
    Save-Releases
  }

  # ============================================================== the channel
  Add-Release '0.4.5-rc.1' -Pre
  $r = Run "$Root\serve.ps1" @('-Update')
  Check ($r.Rc -eq 0 -and (Has $r.Out '0.4.4 is up to date (stable releases')) "a pre-release is not offered on the stable channel:`n$($r.Out)"
  $r = Run "$Root\serve.ps1" @('-Update', '-Prerelease', '-WhatIf')
  Check ($r.Rc -eq 0 -and (Has $r.Out '0.4.4 -> 0.4.5-rc.1 (pre-release)')) "-Prerelease offers it:`n$($r.Out)"
  Check (-not (Test-Path "$Root\user\settings.json")) '-Prerelease saves nothing'
  $r = Run "$Root\serve.ps1" @('-Update', '-Channel', 'prerelease')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'switched to 0.4.5-rc.1') -and (ReadJson "$Root\user\settings.json").update_channel -eq 'prerelease') "-Channel prerelease saves the channel and updates:`n$($r.Out)"
  Check (-not (Test-Path "$Root\versions\0.4.3") -and (Test-Path "$Root\versions\0.4.4")) 'pruned to the active and the previous'
  $r = Run "$Root\serve.ps1" @('-Update', '-Channel', 'nightly')
  Check ($r.Rc -eq 1 -and (Has $r.Out '-Channel takes stable or prerelease')) "an unknown channel is refused:`n$($r.Out)"

  # ============================================================== the notice
  $N = Join-Path $tmp 'notice pkg'
  New-Package $N '0.4.2'
  $script:releases = @(); Add-Release '0.4.3'; Add-Release '0.4.5-rc.1' -Pre
  $cache = Join-Path $env:LOCALAPPDATA 'Brilliance\update-check-full.json'
  $r = Upd $N @('-Notice')
  Check ($r.Rc -eq 0 -and -not $r.Out) "no cache, no notice, no request:`n$($r.Out)"
  Check (-not (Test-Path $cache)) '-Notice alone writes nothing'
  $r = Upd $N @('-StartRefresh', '-WaitRefresh')
  $c = ReadJson $cache
  Check ($r.Rc -eq 0 -and $c.ok -and $c.stable.version -eq '0.4.3' -and $c.prerelease.version -eq '0.4.5-rc.1' -and $c.checked -gt 0) "the refresh caches the newest stable and pre-release:`n$($r.Out)`n$([IO.File]::ReadAllText($cache))"
  $r = Upd $N @('-Notice')
  Check ($r.Out -eq 'Brilliance 0.4.3 is available: .\Updater.exe -Update') "the notice names the stable release only:`n$($r.Out)"
  $r = Run "$N\serve.ps1" @('alpha', '-Cpu', '-WhatIf')
  Check ((Has $r.Out 'HIP_VISIBLE_DEVICES=-1') -and -not (Has $r.Out 'is available:')) "CPU start skips the cached notice:`n$($r.Out)"
  if ($script:updaterExe) {
    $r = Invoke-UpdaterExe "$N\Updater.exe" @('-Notice')
    Check ($r.Rc -eq 0 -and $r.Out.Trim() -eq 'Brilliance 0.4.3 is available: .\Updater.exe -Update') "standalone notice:`n$($r.Out)"
  }
  WriteText "$N\user\settings.json" '{"schema":1,"update_channel":"prerelease"}'
  $r = Upd $N @('-Notice')
  Check ($r.Out -eq 'Brilliance 0.4.5-rc.1 (pre-release) is available: .\Updater.exe -Update') "on the pre-release channel it names the pre-release:`n$($r.Out)"
  # At most once a day.
  Add-Release '0.4.6'
  $r = Upd $N @('-StartRefresh', '-WaitRefresh')
  Check ((ReadJson $cache).stable.version -eq '0.4.3') 'a second refresh within a day does not ask again'
  $c = ReadJson $cache; $c.checked = [int64]$c.checked - 90000; $c.attempted = [int64]$c.attempted - 90000
  [IO.File]::WriteAllText($cache, ($c | ConvertTo-Json -Depth 5), $utf8)
  $r = Upd $N @('-StartRefresh', '-WaitRefresh')
  Check ((ReadJson $cache).stable.version -eq '0.4.6') 'a day later it asks again'
  # The opt-outs.
  $c = ReadJson $cache; $c.checked = 1; $c.attempted = 1
  [IO.File]::WriteAllText($cache, ($c | ConvertTo-Json -Depth 5), $utf8)
  $env:BRILLIANCE_NO_UPDATE_CHECK = '1'
  $r = Upd $N @('-Notice')
  $r2 = Upd $N @('-StartRefresh', '-WaitRefresh')
  Check (-not $r.Out -and (ReadJson $cache).attempted -eq 1) "BRILLIANCE_NO_UPDATE_CHECK=1: no notice and no check:`n$($r.Out)"
  $env:BRILLIANCE_NO_UPDATE_CHECK = $null
  WriteText "$N\user\settings.json" '{"schema":1,"update_check":false}'
  $r = Upd $N @('-Notice')
  $r2 = Upd $N @('-StartRefresh', '-WaitRefresh')
  Check (-not $r.Out -and (ReadJson $cache).attempted -eq 1) "update_check false: no notice and no check:`n$($r.Out)"
  Remove-Item "$N\user\settings.json"
  # Offline: silent, recorded, and the launch never waits.
  $env:BRILLIANCE_UPDATE_API = 'http://127.0.0.1:9/releases'
  Remove-Item $cache
  $r = Upd $N @('-StartRefresh', '-WaitRefresh')
  $c = ReadJson $cache
  Check (-not $r.Out -and $r.Rc -eq 0 -and -not $c.ok -and $c.attempted -gt 0 -and $c.error) "offline: nothing printed, the failure recorded:`n$($r.Out)"
  $r = Upd $N @('-Notice')
  Check (-not $r.Out) 'offline: no notice'
  Remove-Item $cache
  $t0 = Get-Date
  $r = Upd $N @('-Notice', '-StartRefresh')
  $ms = ((Get-Date) - $t0).TotalMilliseconds
  Check ($r.Rc -eq 0 -and -not $r.Out) "the launch-side call prints nothing offline:`n$($r.Out)"
  Write-Host "  (the notice call with a refresh started took $([int]$ms) ms, the PowerShell start included)"
  Check ($ms -lt 10000) "the launch-side call does not wait for the network ($([int]$ms) ms)"
  $env:BRILLIANCE_UPDATE_API = ([Uri]$api).AbsoluteUri
  $r = Run (Join-Path $win 'libexec\update.ps1') @('-PackageDir', $win, '-Notice')
  Check (-not $r.Out) 'a checkout prints no notice'

  Remove-Item $cache
  $r = Upd $N @('-StartRefresh', '-WaitRefresh')

  # ============================================================== a Scoop-style layout
  # Scoop writes its own manifest.json into apps\<app>\<version>\, the same file as MANIFEST.json on
  # Windows; the package is unpacked one folder down (extract_to "Brilliance"), so both survive.
  $S = Join-Path $tmp 'scoop\apps\brilliance\0.4.2'
  New-Package "$S\Brilliance" '0.4.2'
  WriteText "$S\manifest.json" '{"version":"0.4.2","url":"https://example.invalid/b.zip"}'
  WriteText "$S\install.json" '{"architecture":"64bit"}'
  Check ((ReadJson "$S\Brilliance\MANIFEST.json").brilliance -eq '0.4.2' -and (ReadJson "$S\manifest.json").version -eq '0.4.2' -and -not (ReadJson "$S\manifest.json").PSObject.Properties['files']) 'our MANIFEST.json and Scoop''s manifest.json are separate files'
  $r = Run "$S\Brilliance\serve.ps1" @('-Update')
  Check ($r.Rc -eq 1 -and (Has $r.Out 'scoop update brilliance')) "-Update under Scoop points at scoop:`n$($r.Out)"
  $r = Upd "$S\Brilliance" @('-Notice')
  Check ($r.Out -eq 'Brilliance 0.4.6 is available: scoop update brilliance') "the notice under Scoop says scoop update:`n$($r.Out)"

  # ============================================================== a variant package (gfx1200-preview)
  # A release carries both ZIPs. The variant install takes only its own asset, keeps its own check
  # cache, and refuses a download that holds another variant; the normal install never takes it.
  $script:releases = @()
  Add-Release '0.5.0'
  Add-Release '0.5.0' -Variant 'gfx1200-preview' -AddAsset
  $V = Join-Path $tmp 'variant pkg'
  New-Package $V '0.4.9' -Variant 'gfx1200-preview'
  $N = Join-Path $tmp 'normal pkg'
  New-Package $N '0.4.9'
  $r = Run "$V\serve.ps1" @('-Update', '-WhatIf')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'update: package Brilliance-0.5.0-abcdef1-win64-gfx1200-preview.zip')) "a variant install offers its own asset:`n$($r.Out)"
  $r = Run "$N\serve.ps1" @('-Update', '-WhatIf')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'update: package Brilliance-0.5.0-abcdef1-win64-full.zip') -and -not (Has $r.Out 'gfx1200-preview.zip')) "the normal install never takes the variant's asset:`n$($r.Out)"
  Add-Release '0.5.1'
  $r = Run "$V\serve.ps1" @('-Update', '-WhatIf')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'Brilliance 0.4.9 -> 0.5.0') -and -not (Has $r.Out '0.5.1')) "a release without the variant's asset is not offered to it:`n$($r.Out)"
  $null = Upd $V @('-Refresh')
  $vc = Join-Path $env:LOCALAPPDATA 'Brilliance\update-check-gfx1200-preview.json'
  Check ((Test-Path -LiteralPath $vc) -and "$((ReadJson $vc).stable.asset)" -eq 'Brilliance-0.5.0-abcdef1-win64-gfx1200-preview.zip') 'the variant keeps its own check cache, with its own asset'
  $r = Run "$V\serve.ps1" @('-Update')
  Check ($r.Rc -eq 0 -and (ReadJson "$V\current\MANIFEST.json").variant -eq 'gfx1200-preview' -and (ReadJson "$V\current\MANIFEST.json").brilliance -eq '0.5.0') "the variant updates to its own package:`n$($r.Out)"
  Add-Release '0.5.2' -Variant 'gfx1200-preview' -InsideVariant 'none'
  $r = Run "$V\serve.ps1" @('-Update')
  Check ($r.Rc -eq 1 -and (Has $r.Out 'it is the normal package and this install is the gfx1200-preview one') -and (ReadJson "$V\current\MANIFEST.json").brilliance -eq '0.5.0') "a variant asset that holds the normal package is refused:`n$($r.Out)"

  # ============================================================== two editions on one tag
  $script:releases = @()
  $sv = Join-Path $tmp 'server edition'
  $full = Join-Path $tmp 'unmarked full'
  New-Package $sv '2027.06.11' -Edition server
  New-Package $full '2027.06.11' -Components -BundledAcp
  $previous = ReadJson "$sv\MANIFEST.json"
  & $script:priorKtq $previous
  WriteText "$sv\MANIFEST.json" ($previous | ConvertTo-Json -Depth 8)
  $serverManifest = [IO.File]::ReadAllText("$sv\MANIFEST.json")
  $r = Upd $sv @('-Verify')
  Check ($r.Rc -eq 0 -and ($r.Out | ConvertFrom-Json).components.provider_versions.ktq -ceq '2.14.0-r0.7.15') 'Server verifies the prior KTQ tuple'
  $r = Upd $sv @('-Inspect')
  $info = $r.Out | ConvertFrom-Json
  Check ($r.Rc -eq 0 -and $info.edition -ceq 'server' -and $info.variant -ceq '' -and
         $info.components.schema -eq 2 -and $info.components.individual_updates -eq $false -and
         $info.components.items.python -and $info.components.items.ffmpeg -and $info.components.items.ktq -and
         -not $info.components.items.desktop -and -not $info.components.items.betterbench -and
         -not $info.components.items.goose -and -not $info.components.items.upi) "Server summary excludes Full components: $($r.Out)"
  Check (@($info.products.PSObject.Properties).Count -eq 2 -and $info.products.server.version -ceq '2027.06.11' -and
         $info.products.updater.manifest -ceq 'components/updater/MANIFEST.json') 'Server -Inspect reports only Server and Updater'
  $r = Upd $full @('-Inspect')
  Check ($r.Rc -eq 0 -and ($r.Out | ConvertFrom-Json).edition -ceq 'full') 'an older unmarked install is Full'

  foreach ($fault in 'case','null','array','unknown','name','variant','missing contract','schema','provenance','upi','launcher','individual') {
    $m = ConvertFrom-Json $serverManifest
    $reason = 'invalid MANIFEST.json edition'
    switch ($fault) {
      'case' { $m.edition = 'Server' }
      'null' { $m.edition = $null }
      'array' { $m.edition = @('server') }
      'unknown' { $m.edition = 'lite' }
      'name' { $m.package = $m.package -replace '-server$', ''; $reason = 'package name disagrees with edition' }
      'variant' { $m | Add-Member -NotePropertyName variant -NotePropertyValue 'server'; $reason = 'server edition forbids variant' }
      'missing contract' { $m.PSObject.Properties.Remove('components'); $reason = 'requires components schema 2' }
      'schema' { $m.components.schema = 1; $reason = 'requires components schema 2' }
      'provenance' { $m | Add-Member -NotePropertyName goose_scheduler -NotePropertyValue $null; $reason = 'forbids goose_scheduler' }
      'upi' { $m | Add-Member -NotePropertyName upi -NotePropertyValue $null; $reason = 'forbids upi' }
      'launcher' {
        $m.files.PSObject.Properties.Remove('Brilliance Server.cmd')
        $m.components = UpdComponentsBlock $m
        $reason = 'lacks Brilliance Server.cmd'
      }
      'individual' { $m.components.individual_updates = $true; $reason = 'individual_updates must be disabled' }
    }
    WriteText "$sv\MANIFEST.json" ($m | ConvertTo-Json -Depth 8)
    $r = Upd $sv @('-Inspect')
    Check ($r.Rc -eq 1 -and (Has $r.Out $reason)) "Server rejects $fault locally: $($r.Out)"
  }
  WriteText "$sv\MANIFEST.json" $serverManifest
  $before = Snapshot $sv
  Add-Release '2027.06.12' -Edition server -MutateManifest $script:priorKtq
  $r = Upd $sv @()
  Check ($r.Rc -eq 1 -and (Has $r.Out 'requires current provider versions') -and
         (Snapshot $sv) -eq $before) 'a forward update cannot reuse the prior KTQ tuple'
  Add-Release '2027.06.12' -Edition full -Components
  $r = Upd $sv @()
  Check ($r.Rc -eq 1 -and (Has $r.Out 'no matching Server package') -and -not (Has $r.Out 'downloading') -and
         (Snapshot $sv) -eq $before) "missing Server asset leaves the install alone: $($r.Out)"
  Add-Release '2027.06.12' -Edition server -InsideEdition full -Components -AddAsset
  $r = Upd $sv @()
  Check ($r.Rc -eq 1 -and (Has $r.Out 'wrong edition') -and (Snapshot $sv) -eq $before) "Server rejects a Full ZIP under its name: $($r.Out)"
  Add-Release '2027.06.12' -Edition full -InsideEdition server
  $r = Upd $full @()
  Check ($r.Rc -eq 1 -and (Has $r.Out 'wrong edition') -and -not (Test-Path "$full\versions")) "legacy Full rejects Server under its name: $($r.Out)"
  foreach ($extra in 'bin/DEVICE_TEST.exe', 'share/radiance/quantizers/LIBQUANT.dll', 'tools/UPI/upi.exe') {
    Add-Release '2027.06.12' -Edition server -InjectPath $extra
    $r = Upd $sv @()
    Check ($r.Rc -eq 1 -and (Has $r.Out "server edition forbids $extra") -and
           (Snapshot $sv) -eq $before) "Server refuses rehashed $extra : $($r.Out)"
  }

  Add-Release '2027.06.12' -Bootstrap
  Add-Release '2027.06.12' -Edition server -AddAsset -SplitEngine
  Add-Release '2027.06.12' -Edition full -Components -AddAsset -SplitEngine
  Add-Release '2027.06.13-rc.1' -Pre -Bootstrap
  Add-Release '2027.06.13-rc.1' -Pre -Components -AddAsset
  Add-Release '2027.06.13-rc.1' -Pre -Edition server -AddAsset
  Add-Release '2027.06.14' -Bootstrap
  Add-Release '2027.06.15-rc.1' -Pre -Bootstrap
  $null = Upd $sv @('-Refresh')
  $null = Upd $full @('-Refresh')
  $cacheDir = Join-Path $env:LOCALAPPDATA 'Brilliance'
  Check ((ReadJson "$cacheDir\update-check-server.json").stable.asset -ceq 'Brilliance-2027.06.12-abcdef1-win64-server.zip' -and
         (ReadJson "$cacheDir\update-check-full.json").stable.asset -ceq 'Brilliance-2027.06.12-abcdef1-win64-full.zip') 'Server and Full refresh distinct assets and caches'
  foreach ($edition in 'full', 'server') {
    $pkg = if ($edition -eq 'full') { $full } else { $sv }
    $cachePath = "$cacheDir\update-check-$edition.json"
    $cached = ReadJson $cachePath
    $previewName = "Brilliance-2027.06.13-rc.1-abcdef1-win64-$edition.zip"
    $r = Upd $pkg @('-WhatIf', '-Prerelease')
    Check ($cached.prerelease.asset -ceq $previewName -and $r.Rc -eq 0 -and (Has $r.Out $previewName)) "$edition selects its own preview even with newer bootstraps"
    $cached.stable.asset = 'Brilliance-2027.06.12-abcdef1-win64.zip'
    WriteText $cachePath ($cached | ConvertTo-Json -Depth 5)
    $r = Upd $pkg @('-Notice')
    Check ($r.Rc -eq 0 -and -not $r.Out) "$edition ignores a cached bootstrap"
  }
  $r = Upd $full @()
  Check ($r.Rc -eq 0 -and (ReadJson "$full\current\MANIFEST.json").edition -ceq 'full' -and
         (Test-Path "$full\Brilliance Desktop.exe") -and (Test-Path "$full\current\tools\upi\upi.exe") -and
         -not (Test-Path "$full\current\tools\goose")) "new updater migrates unmarked Goose Full to upi: $($r.Out)"
  $legacyMf = "$full\versions\2027.06.11\MANIFEST.json"
  $legacyText = [IO.File]::ReadAllText($legacyMf)
  $bootstrap = ConvertFrom-Json $legacyText
  $bootstrap | Add-Member -NotePropertyName handoff -NotePropertyValue 'legacy-to-full'
  WriteText $legacyMf ($bootstrap | ConvertTo-Json -Depth 8)
  $r = Upd "$full\current" @('-Rollback')
  Check ($r.Rc -eq 1 -and (Has $r.Out 'handoff bootstrap') -and (LinkTarget "$full\current") -eq "$full\versions\2027.06.12") 'Full cannot roll back to a bootstrap'
  WriteText $legacyMf $legacyText
  $r = Upd "$full\current" @('-Rollback')
  Check ($r.Rc -eq 0 -and (LinkTarget "$full\current") -eq "$full\versions\2027.06.11" -and
         (Test-Path "$full\current\tools\goose\goose-acp.exe")) "Full rolls back to unmarked Goose Full: $($r.Out)"
  Add-Release '2027.06.11' -Bootstrap
  WriteText "$full\current\tools\goose\goose-acp.exe" 'damaged'
  $r = Upd "$full\current" @('-Repair')
  Check ($r.Rc -eq 1 -and (Has $r.Out 'could not find the exact installed release') -and -not (Has $r.Out 'downloading')) 'Full repair ignores a bootstrap even at the exact installed version'
  Add-Release '2027.06.11' -Components -BundledAcp -AddAsset
  $r = Upd "$full\current" @('-Repair')
  Check ($r.Rc -eq 0 -and (Sha "$full\current\tools\goose\goose-acp.exe") -eq
         (ReadJson "$full\current\MANIFEST.json").files.'tools/goose/goose-acp.exe') "repair restores the legacy Goose layout: $($r.Out)"
  WriteText "$sv\profiles\local.yaml" '# my profile'
  $r = Run "$sv\serve.ps1" @('-Update')
  Check ($r.Rc -eq 0 -and (ReadJson "$sv\current\MANIFEST.json").edition -ceq 'server' -and
         (Test-Path "$sv\current\bin\brl_engine.dll") -and -not (Test-Path "$sv\current\runtime\brt\brl_engine.dll") -and
         (Test-Path "$sv\user\profiles\local.yaml") -and (Test-Path "$sv\Updater.exe") -and
         (Test-Path "$sv\Brilliance Server.cmd") -and -not (Test-Path "$sv\Brilliance Desktop.exe") -and
         -not (Has ([IO.File]::ReadAllText("$sv\README.txt")) 'Desktop')) "Server migrates with its launchers and profiles: $($r.Out)"
  WriteText "$sv\current\bin\radiance.exe" 'damaged'
  [IO.File]::Delete("$sv\current\bin\brl_engine.dll")
  [IO.File]::Delete("$sv\current\bin\brl_diagnostics.dll")
  $paired = $script:releases
  Add-Release '2027.06.12' -Edition server -InsideEdition full -Components
  $r = Upd "$sv\current" @('-Repair')
  Check ($r.Rc -eq 1 -and (Has $r.Out 'wrong edition') -and
         [IO.File]::ReadAllText("$sv\current\bin\radiance.exe") -eq 'damaged') "Server repair refuses Full: $($r.Out)"
  $script:releases = $paired
  Save-Releases
  $r = Upd "$sv\current" @('-Repair')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'win64-server.zip')) "Server repairs from its exact build: $($r.Out)"
  $r = Upd "$sv\current" @('-Verify')
  Check ($r.Rc -eq 0 -and ($r.Out | ConvertFrom-Json).edition -ceq 'server') "Server verifies after repair: $($r.Out)"
  $priorMf = "$sv\versions\2027.06.11\MANIFEST.json"
  WriteText $priorMf ([IO.File]::ReadAllText("$full\current\MANIFEST.json"))
  $r = Upd "$sv\current" @('-Inspect')
  $summary = ($r.Out | ConvertFrom-Json).rollback
  Check ($r.Rc -eq 0 -and -not $summary.available -and (Has $summary.reason 'wrong edition')) 'rollback summary rejects unmarked Full in a Server install'
  $r = Upd "$sv\current" @('-Rollback')
  Check ($r.Rc -eq 1 -and (Has $r.Out 'wrong edition') -and (LinkTarget "$sv\current") -eq "$sv\versions\2027.06.12") "Server refuses rollback to Full: $($r.Out)"
  $r = Upd "$sv\versions\2027.06.11" @('-WhatIf')
  Check ($r.Rc -eq 1 -and (Has $r.Out 'wrong edition')) "an inactive Full cannot drive a Server update: $($r.Out)"
  WriteText $priorMf $serverManifest
  $strayEngine = "$sv\versions\2027.06.11\bin\brl_engine.dll"
  WriteText $strayEngine 'unmanaged'
  $r = Upd "$sv\current" @('-Rollback')
  Check ($r.Rc -eq 1 -and (Has $r.Out 'bin/brl_engine.dll is not in MANIFEST.json') -and
         (LinkTarget "$sv\current") -eq "$sv\versions\2027.06.12") "schema 2 rollback rejects an unlisted engine: $($r.Out)"
  [IO.File]::Delete($strayEngine)
  $r = Run "$sv\serve.ps1" @('-Update', '-Rollback')
  Check ($r.Rc -eq 0 -and (LinkTarget "$sv\current") -eq "$sv\versions\2027.06.11" -and
         -not (Test-Path "$sv\current\bin\brl_engine.dll") -and
         -not (Test-Path "$sv\Brilliance Desktop.exe")) "Server rolls back to Server: $($r.Out)"
  $kernel = "$sv\current\share\radiance-ktq\kernels\ktqi.dll"
  WriteText $kernel 'damaged'
  Add-Release '2027.06.11' -Edition server
  $r = Upd "$sv\current" @('-Repair')
  Check ($r.Rc -eq 1 -and (Has $r.Out 'provider versions disagree') -and
         [IO.File]::ReadAllText($kernel) -eq 'damaged') 'repair refuses a different reviewed tuple despite matching file hashes'
  Add-Release '2027.06.11' -Edition server -MutateManifest $script:priorKtq
  $r = Upd "$sv\current" @('-Repair')
  Check ($r.Rc -eq 0 -and (Sha $kernel) -ceq $previous.files.'share/radiance-ktq/kernels/ktqi.dll') "repair restores the prior KTQ build: $($r.Out)"

  # The handoff runs the modern updater against the restored legacy active
  # directory. Its stable-only policy is independent of saved preferences.
  $legacyActive = "$full\versions\2027.06.11"
  $settingsPath = "$full\user\settings.json"
  WriteText $settingsPath '{"schema":1,"update_channel":"prerelease","update_check":false}'
  $settingsHash = Sha $settingsPath
  $r = Upd "$sv\current" @('-StableFullMigration')
  Check ($r.Rc -ne 0 -and (Has $r.Out 'requires a Full installation')) 'stable Full migration refuses Server'
  foreach ($extra in @(@('-Prerelease'), @('-Channel', 'stable'), @('-Rollback'), @('-Refresh'), @('-Repair'), @('-WhatIf'))) {
    $r = Upd $legacyActive (@('-StableFullMigration') + $extra)
    Check ($r.Rc -ne 0 -and (Has $r.Out 'takes no other switches')) "stable migration refuses $extra"
  }
  Add-Release '2027.06.16' -Edition server
  $r = Upd $legacyActive @('-WhatIf')
  Check ($r.Rc -eq 0 -and (Has $r.Out '2027.06.13-rc.1-abcdef1-win64-full.zip')) 'normal update still honors the saved preview channel'
  $mixed = $script:releases
  Remove-Release '2027.06.12'
  Add-Release '2027.06.17-rc.1' -Components
  Add-Release '2027.06.18' -Components -Pre
  $r = Upd $legacyActive @('-StableFullMigration')
  Check ($r.Rc -eq 1 -and (Has $r.Out 'no newer stable Full') -and -not (Has $r.Out 'downloading')) 'migration fails closed with only newer Server, bootstrap and preview assets'
  Add-Release '2027.06.12' -Components
  $script:releases[-1].assets[0].Remove('digest')
  Save-Releases
  $r = Upd $legacyActive @('-StableFullMigration')
  Check ($r.Rc -eq 1 -and (Has $r.Out 'GitHub SHA-256 asset digest')) 'migration requires a GitHub digest'
  $script:releases[-1].assets[0].digest = 'sha256:' + ('0' * 64)
  Save-Releases
  $r = Upd $legacyActive @('-StableFullMigration')
  Check ($r.Rc -eq 1 -and (Has $r.Out 'GitHub SHA-256 asset digest')) 'migration rejects a digest that differs from the sidecar'
  $faults = [ordered]@{
    'snapshot' = { param($m) $m.source_commit = 'b' * 40 }
    'products' = { param($m) $m.components.PSObject.Properties.Remove('products') }
    'edition' = { param($m) $m.PSObject.Properties.Remove('edition') }
    'package name' = { param($m) $m.package = $m.package -replace '-full$', '' }
  }
  foreach ($fault in $faults.Keys) {
    Add-Release '2027.06.12' -Components -MutateManifest $faults[$fault]
    $r = Upd $legacyActive @('-StableFullMigration')
    Check ($r.Rc -eq 1 -and (Has $r.Out $fault) -and (LinkTarget "$full\current") -eq $legacyActive) "migration refuses invalid $fault and retains Goose: $($r.Out)"
  }
  Add-Release '2027.06.12' -Components -BundledAcp
  $r = Upd $legacyActive @('-StableFullMigration')
  Check ($r.Rc -eq 1 -and (Has $r.Out 'Full with upi')) 'migration refuses a Goose download'
  $script:releases = $mixed
  Save-Releases
  $r = Upd $legacyActive @('-StableFullMigration')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'downloading Brilliance-2027.06.12-abcdef1-win64-full.zip') -and
         (LinkTarget "$full\current") -eq "$full\versions\2027.06.12" -and (Sha $settingsPath) -eq $settingsHash -and
         (ReadJson "$full\update-state.json").previous -ceq '2027.06.11') "migration installs only stable Full and preserves settings and rollback: $($r.Out)"

  # ============================================================== date versions (after 0.4.6)
  # Releases after 0.4.6 are named by their ship date (v2026.12.13; README, "Version names"). They
  # rank above 0.4.6, every 0.x and 0.3.0-alpha.N; a zero-padded month (2027.01.05) ranks as its number;
  # a date's release candidate (2026.12.14-rc1) is a pre-release below that date.
  $script:releases = @()
  Add-Release '0.3.0-alpha.5' -Pre
  Add-Release '0.4.6'
  Add-Release '0.4.5'
  Add-Release '2026.12.13'
  $D = Join-Path $tmp 'date pkg'
  New-Package $D '0.4.6'
  $r = Run "$D\serve.ps1" @('-Update', '-WhatIf')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'Brilliance 0.4.6 -> 2026.12.13') -and (Has $r.Out 'update: package Brilliance-2026.12.13-abcdef1-win64-full.zip')) "0.4.6 is offered 2026.12.13:`n$($r.Out)"
  $dc = Join-Path $env:LOCALAPPDATA 'Brilliance\update-check-full.json'
  if (Test-Path -LiteralPath $dc) { [IO.File]::Delete($dc) }
  $r = Upd $D @('-StartRefresh', '-WaitRefresh')
  Check ($r.Rc -eq 0 -and (ReadJson $dc).stable.version -eq '2026.12.13' -and (ReadJson $dc).prerelease.version -eq '2026.12.13') "the refresh caches 2026.12.13 as the newest stable and pre-release-channel release:`n$($r.Out)`n$([IO.File]::ReadAllText($dc))"
  $r = Upd $D @('-Notice')
  Check ($r.Out -eq 'Brilliance 2026.12.13 is available: .\Updater.exe -Update') "the notice names 2026.12.13:`n$($r.Out)"
  $r = Run "$D\serve.ps1" @('-Update')
  Check ($r.Rc -eq 0 -and (ReadJson "$D\current\MANIFEST.json").brilliance -eq '2026.12.13' -and (Test-Path "$D\versions\2026.12.13\serve.ps1") -and (Test-Path "$D\versions\0.4.6\serve.ps1")) "0.4.6 updates to 2026.12.13 in versions\2026.12.13, keeping 0.4.6:`n$($r.Out)"
  Add-Release '0.4.7'
  $r = Run "$D\serve.ps1" @('-Update', '-WhatIf')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'Brilliance 2026.12.13 is up to date') -and -not (Has $r.Out '-> 0.4.7')) "a 0.4.7 published later is not newer than 2026.12.13:`n$($r.Out)"
  Add-Release '2026.12.14-rc1' -Pre
  $r = Run "$D\serve.ps1" @('-Update', '-WhatIf')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'Brilliance 2026.12.13 is up to date')) "the stable channel is not offered 2026.12.14-rc1:`n$($r.Out)"
  $r = Run "$D\serve.ps1" @('-Update', '-WhatIf', '-Prerelease')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'Brilliance 2026.12.13 -> 2026.12.14-rc1')) "-Prerelease offers 2026.12.14-rc1:`n$($r.Out)"
  Add-Release '2027.01.05'
  Add-Release '2026.12.31'
  $r = Run "$D\serve.ps1" @('-Update')
  Check ($r.Rc -eq 0 -and (ReadJson "$D\current\MANIFEST.json").brilliance -eq '2027.01.05') "2027.01.05 is the newest, over 2026.12.31:`n$($r.Out)"
  $st = ReadJson "$D\update-state.json"
  Check ($st.active -eq '2027.01.05' -and $st.previous -eq '2026.12.13') "update-state.json names 2027.01.05 and 2026.12.13:`n$($st | ConvertTo-Json -Compress)"
  $prior = "$D\versions\2026.12.13"
  $supervisor = "$prior\runtime\brt\radiance.exe"
  $manifest = "$prior\MANIFEST.json"
  $original = [IO.File]::ReadAllText($manifest)
  $content = [IO.File]::ReadAllText($supervisor)
  foreach ($fault in 'missing','changed','omitted') {
    if ($fault -eq 'missing') { [IO.File]::Delete($supervisor) }
    if ($fault -eq 'changed') { WriteText $supervisor 'corrupt' }
    if ($fault -eq 'omitted') {
      $m = ReadJson $manifest
      $m.files.PSObject.Properties.Remove('dashboard/model_plugins.py')
      WriteText $manifest ($m | ConvertTo-Json -Depth 5)
    }
    $r = Run "$D\serve.ps1" @('-Update', '-Rollback')
    Check ($r.Rc -eq 1 -and (Has $r.Out 'not switched') -and (ReadJson "$D\current\MANIFEST.json").brilliance -eq '2027.01.05') "rollback refuses $fault runtime component: $($r.Out)"
    WriteText $supervisor $content
    WriteText $manifest $original
  }
  $r = Run "$D\serve.ps1" @('-Update', '-Rollback')
  Check ($r.Rc -eq 0 -and (ReadJson "$D\current\MANIFEST.json").brilliance -eq '2026.12.13') "-Rollback returns to 2026.12.13:`n$($r.Out)"
  Add-Release '2027.01.06' -ClaimVer '2027.01.07'
  $r = Run "$D\serve.ps1" @('-Update')
  Check ($r.Rc -eq 1 -and (Has $r.Out "MANIFEST.json says version '2027.01.07'") -and (ReadJson "$D\current\MANIFEST.json").brilliance -eq '2026.12.13') "a date package whose MANIFEST names another date is refused:`n$($r.Out)"

  # ============================================================== bundled ACP (Goose CLI removed)
  $script:releases = @()
  $B = Join-Path $tmp 'bundled acp pkg'
  New-Package $B '2027.01.01' -BundledAcp
  Add-Release '2027.02.04' -BundledAcp -EmptyStub
  $r = Run "$B\serve.ps1" @('-Update')
  Check ($r.Rc -eq 1 -and (Has $r.Out 'tiny compatibility launcher') -and -not (Test-Path "$B\versions")) 'an empty compatibility launcher is refused'
  $script:releases = @()
  Add-Release '2027.02.02' -BundledAcp -OmitFiles @('dashboard/goose_memory.py')
  $r = Run "$B\serve.ps1" @('-Update')
  Check ($r.Rc -eq 1 -and (Has $r.Out 'no dashboard/goose_memory.py') -and -not (Test-Path "$B\versions")) "a bundled ACP package missing goose_memory.py is refused:`n$($r.Out)"
  $script:releases = @()
  Add-Release '2027.02.03' -BundledAcp -WithLegacyCli
  $r = Run "$B\serve.ps1" @('-Update')
  Check ($r.Rc -eq 1 -and (Has $r.Out 'invalid bundled ACP scheduler identity') -and -not (Test-Path "$B\versions")) "a bundled ACP package still carrying goose_cli.py is refused:`n$($r.Out)"
  $script:releases = @()
  Add-Release '2027.02.01' -BundledAcp
  $previous = Join-Path $tmp 'optional to bundled'
  New-Package $previous '2026.12.13'
  $r = Run "$previous\serve.ps1" @('-Update')
  Check ($r.Rc -eq 0 -and (ReadJson "$previous\current\MANIFEST.json").goose_scheduler.delivery -eq 'bundled-acp') 'optional CLI upgrades to bundled ACP'
  $r = Run "$previous\serve.ps1" @('-Update', '-Rollback')
  Check ($r.Rc -eq 0 -and (ReadJson "$previous\current\MANIFEST.json").goose_scheduler.delivery -eq 'optional') 'bundled ACP rolls back to the optional CLI layout'
  $r = Run "$B\serve.ps1" @('-Update')
  Check ($r.Rc -eq 0 -and (ReadJson "$B\current\MANIFEST.json").goose_scheduler.delivery -eq 'bundled-acp') "bundled ACP package installs:`n$($r.Out)"
  foreach ($name in 'goose_native_mcp.py', 'goose_memory.py', 'goose_tutorial.py') {
    Check (Test-Path "$B\current\dashboard\$name") "$name is in the active bundled ACP package"
  }
  Check (-not (Test-Path "$B\current\dashboard\goose_cli.py")) 'goose_cli.py is not in the active bundled ACP package'
  $r = Run "$B\serve.ps1" @('-Update', '-Rollback')
  Check ($r.Rc -eq 0 -and (ReadJson "$B\current\MANIFEST.json").brilliance -eq '2027.01.01') "-Rollback to the bundled ACP version checks its modules:`n$($r.Out)"
  $r = Run "$B\serve.ps1" @('-Update', '-Rollback')
  Check ($r.Rc -eq 0 -and (ReadJson "$B\current\MANIFEST.json").brilliance -eq '2027.02.01') "-Rollback again returns to 2027.02.01:`n$($r.Out)"

  # ============================================================== rollback integrity of all shipped code
  # -Update -Rollback checks every file MANIFEST.json lists (except editable profiles\), so separate
  # plugin homes, tools, runtime\python and root launchers are verified on both BRT and older packages.
  $priorRel7 = $script:releases
  try {
    $K = Join-Path $tmp 'rollback integrity brt'
    New-Package $K '2026.12.13'
    $script:releases = @(); Add-Release '2027.03.10'
    $r = Run "$K\serve.ps1" @('-Update')
    Check ($r.Rc -eq 0 -and (LinkTarget "$K\current") -eq "$K\versions\2027.03.10") "setup for BRT rollback integrity reaches 2027.03.10:`n$($r.Out)"
    $pv = "$K\versions\2026.12.13"
    foreach ($case in @(
        @('share\radiance-looper\kernels\loopk.dll', 'change'),
        @('tools\serve-bg.ps1', 'change'),
        @('tools\stop-server.ps1', 'missing'),
        @('runtime\python\python.exe', 'change'),
        @('Brilliance Desktop.exe', 'change'),
        @('Brilliance Server.cmd', 'missing'))) {
      $p = Join-Path $pv $case[0]
      $bytes = [IO.File]::ReadAllBytes($p)
      if ($case[1] -eq 'missing') { [IO.File]::Delete($p) } else { [IO.File]::WriteAllText($p, "corrupted $($case[0])", $utf8) }
      $r = Run "$K\serve.ps1" @('-Update', '-Rollback')
      Check ($r.Rc -eq 1 -and (Has $r.Out 'not switched') -and (LinkTarget "$K\current") -eq "$K\versions\2027.03.10") "BRT rollback refuses $($case[1]) $($case[0]):`n$($r.Out)"
      [IO.File]::WriteAllBytes($p, $bytes)
    }
    # Editable profiles and unlisted user files in a version folder do not block rollback.
    WriteText "$pv\profiles\alpha.yaml" "# alpha edited in the previous folder`n"
    WriteText "$pv\local-notes.txt" "a note of mine`n"
    $r = Run "$K\serve.ps1" @('-Update', '-Rollback')
    Check ($r.Rc -eq 0 -and (LinkTarget "$K\current") -eq $pv -and (Has ([IO.File]::ReadAllText("$K\current\profiles\alpha.yaml")) 'edited in the previous folder')) "rollback still allows edited profiles and unlisted user files:`n$($r.Out)"

    # Older package (0.4.2: no BRT block, no scheduler block) and a compatibility layout missing a
    # libexec\brilliance\ script that its MANIFEST.json never listed.
    $K2 = Join-Path $tmp 'rollback integrity old'
    New-Package $K2 '0.4.2'
    $script:releases = @(); Add-Release '0.4.4'
    $r = Run "$K2\serve.ps1" @('-Update')
    Check ($r.Rc -eq 0 -and (LinkTarget "$K2\current") -eq "$K2\versions\0.4.4") "setup for 0.4.2 rollback integrity reaches 0.4.4:`n$($r.Out)"
    $pv2 = "$K2\versions\0.4.2"
    $binOld = Join-Path $pv2 'bin\radiance.exe'
    $binBytes = [IO.File]::ReadAllBytes($binOld)
    [IO.File]::WriteAllText($binOld, 'corrupted bin', $utf8)
    $r = Run "$K2\serve.ps1" @('-Update', '-Rollback')
    Check ($r.Rc -eq 1 -and (Has $r.Out 'not switched')) "0.4.2 rollback checks bin\radiance.exe hash too:`n$($r.Out)"
    [IO.File]::WriteAllBytes($binOld, $binBytes)
    # Drop update.ps1 as a package that never shipped it (not in MANIFEST.json either): tolerated.
    [IO.File]::Delete("$pv2\libexec\brilliance\update.ps1")
    $m2 = ReadJson "$pv2\MANIFEST.json"
    $m2.files.PSObject.Properties.Remove('libexec/brilliance/update.ps1')
    WriteText "$pv2\MANIFEST.json" ($m2 | ConvertTo-Json -Depth 5)
    $r = Run "$K2\serve.ps1" @('-Update', '-Rollback')
    Check ($r.Rc -eq 0 -and (LinkTarget "$K2\current") -eq $pv2) "compatibility: older version without libexec update.ps1 still rolls back:`n$($r.Out)"
  } finally {
    $script:releases = $priorRel7
    Save-Releases
  }

  # ============================================================== active Desktop guard
  # Get-UpdServers also watches the active Desktop host (bin\BrillianceDashboard.exe), whose
  # mapped DLLs can block migration or cleanup. Nothing is stopped, and a Desktop from another
  # install is not counted.
  $guard = Join-Path $tmp 'desktop-guard.ps1'
  WriteText $guard @'
param([string]$Script, [string]$Root, [string]$DesktopPath)
$ErrorActionPreference = 'Stop'
$ast = [Management.Automation.Language.Parser]::ParseFile($Script, [ref]$null, [ref]$null)
$keep = @($ast.EndBlock.Statements | Where-Object {
  $_ -is [Management.Automation.Language.FunctionDefinitionAst] -or $_ -is [Management.Automation.Language.AssignmentStatementAst] })
. ([scriptblock]::Create((($keep | ForEach-Object { $_.Extent.Text }) -join "`n")))
function Test-UpdElevated { return $true }
function Get-CimInstance {
  param([string]$ClassName, [string]$Filter = '')
  if ($ClassName -ne 'Win32_Process' -or $Filter -notlike '*BrillianceDashboard.exe*') { return @() }
  return @([pscustomobject]@{ ProcessId = 987654; ExecutablePath = $DesktopPath })
}
try { Assert-UpdNoServer $Root } catch { Write-Host $_.Exception.Message; exit 1 }
'@
  $r = Run $guard @('-Script', (Join-Path $win 'libexec\update.ps1'), '-Root', $Root, '-DesktopPath', "$Root\current\bin\BrillianceDashboard.exe")
  Check ($r.Rc -eq 1 -and (Has $r.Out 'Brilliance Desktop from this install is running') -and (Has $r.Out 'pid 987654')) "the active Desktop host refuses -Update:`n$($r.Out)"
  $r = Run $guard @('-Script', (Join-Path $win 'libexec\update.ps1'), '-Root', $Root, '-DesktopPath', "$tmp\elsewhere\bin\BrillianceDashboard.exe")
  Check ($r.Rc -eq 0) "a Desktop host from another install does not count:`n$($r.Out)"

  # ============================================================== real root Updater.exe, offline
  if ($script:updaterExe) {
    $priorRel8 = $script:releases
    try {
      $script:releases = @(); Add-Release '0.5.0'; Add-Release '0.5.1'
      $U = Join-Path $tmp 'Updater exe root'
      New-Package $U '0.5.0'
      $exe = Join-Path $U 'Updater.exe'
      $env:BRILLIANCE_UPDATE_TEST_PROCS = 'none'
      $uHash = Sha $exe
      $uBefore = Snapshot $U
      $r = Invoke-UpdaterExe $exe @('-WhatIf')
      Check ($r.Rc -eq 0 -and (Has $r.Out '0.5.0 -> 0.5.1') -and (Has $r.Out 'nothing was downloaded or changed')) "Updater.exe -WhatIf previews the whole-package update:`n$($r.Out)"
      Check ((Snapshot $U) -eq $uBefore) 'Updater.exe -WhatIf changed nothing'

      # The root Updater.exe itself runs this first conversion, so it is in use throughout.
      $r = Invoke-UpdaterExe $exe @('-Update')
      Check ($r.Rc -eq 0 -and (Has $r.Out 'Brilliance 0.5.1 is active')) "Updater.exe -Update installs the whole package:`n$($r.Out)"
      Check ((Sha $exe) -eq $uHash) 'in-use root Updater.exe survived first conversion byte for byte'
      Check ((LinkTarget "$U\current") -eq "$U\versions\0.5.1" -and (Sha "$U\versions\0.5.1\Updater.exe") -eq $uHash) 'the new version ships Updater.exe and is active'
      $r = Invoke-UpdaterExe $exe @('-Rollback')
      Check ($r.Rc -eq 0 -and (Has $r.Out 'switched back to 0.5.0')) "Updater.exe -Rollback returns to 0.5.0:`n$($r.Out)"
      Check ((Sha $exe) -eq $uHash -and (LinkTarget "$U\current") -eq "$U\versions\0.5.0") 'root Updater.exe survived rollback and the previous version is active'
      $r = Invoke-UpdaterExe $exe @('-WhatIf')
      Check ($r.Rc -eq 0 -and (Has $r.Out '0.5.0 -> 0.5.1') -and (Has $r.Out 'nothing was downloaded or changed')) "Updater.exe still works after rollback:`n$($r.Out)"

      # Old ZIP without Updater.exe: the new release publishes it at the root; rollback keeps it.
      $V = Join-Path $tmp 'Updater exe from old zip'
      New-Package $V '0.5.2' -OmitFiles @('Updater.exe')
      $script:releases = @(); Add-Release '0.5.3'
      $r = Run "$V\serve.ps1" @('-Update')
      Check ($r.Rc -eq 0 -and (Test-Path "$V\Updater.exe") -and (Sha "$V\Updater.exe") -eq $uHash) "an old ZIP without Updater.exe gains it on upgrade:`n$($r.Out)"
      $r = Run "$V\serve.ps1" @('-Update', '-Rollback')
      Check ($r.Rc -eq 0 -and (Sha "$V\Updater.exe") -eq $uHash -and (LinkTarget "$V\current") -eq "$V\versions\0.5.2") "rollback to an old ZIP keeps root Updater.exe:`n$($r.Out)"
      $r = Invoke-UpdaterExe (Join-Path $V 'Updater.exe') @('-WhatIf')
      Check ($r.Rc -eq 0 -and (Has $r.Out '0.5.2 -> 0.5.3')) "root Updater.exe previews the next whole-package update:`n$($r.Out)"
    } finally {
      $script:releases = $priorRel8
    }
  }

}

function Test-Repair {
  # This matrix can run in its own CTest process with an independent package and local feed.
  $sv = Join-Path $tmp 'repair server edition'
  New-Package $sv '2027.06.11' -Edition server
  $serverManifest = [IO.File]::ReadAllText("$sv\MANIFEST.json")
  # ============================================================== standalone -Inspect, -Verify, -Repair
  # Stage 4's Updater.exe invokes update.ps1 -PackageDir <active> with one exclusive mode: -Inspect
  # (local component and rollback summary), -Verify (local managed hashes, missing and corrupt,
  # tolerating user files), -Repair (exact installed release from this offline feed, verified
  # checksum, variant, identity and file list). Invalid component contracts fail closed.
  $priorRel9 = $script:releases
  $priorApi9 = $env:BRILLIANCE_UPDATE_API
  try {
    $P = Join-Path $tmp 'standalone flat'
    New-Package $P '2027.05.01' -Components
    Check-UpdProductContracts ([IO.File]::ReadAllText("$P\MANIFEST.json")) $serverManifest
    $script:releases = @()
    Add-Release '2027.05.01' -Components
    Add-Release '2027.05.02' -Components
    # Each negative case changes only the installed release. Keep the newer decoy byte-identical.
    $newerRelease = $script:releases[-1]
    function Set-RepairFeed([hashtable]$changes) {
      $script:releases = @()
      Add-Release '2027.05.01' -Components @changes
      $script:releases += $newerRelease
      Save-Releases
    }
    $m0 = ReadJson "$P\MANIFEST.json"
    Check ($m0.components.schema -eq 2 -and -not $m0.components.individual_updates -and
           @($m0.components.items.PSObject.Properties).Count -ge 9) 'the fixture has a schema 2 component contract with individual updates disabled'
    $items = $m0.components.items
    Check ($items.upi.version -ceq '0.5.15' -and $m0.upi.sha256 -ceq $m0.files.'tools/upi/upi.exe' -and
           -not $items.goose -and -not $m0.goose_scheduler) 'Full pins upi without Goose'
    Check ($items.ktq.paths -ccontains 'share/radiance-ktq/architectures/qwen4_ktq.dll' -and
           $items.ktq.paths -ccontains 'share/radiance-ktq/architectures/gemma4_ktq.dll' -and
           $items.ktq.paths -ccontains 'share/radiance-ktq/architectures/nemotron35_embed_ktq.dll' -and
           $items.ktq.paths -ccontains 'share/radiance-ktq/kernels/ktqi.dll' -and
           @($items.ktq.paths -cmatch '^share/radiance-ktq/.*\.dll$').Count -eq 13) 'KTQ owns its isolated architectures and kernels'
    Check (-not $items.gguf -and -not $items.q4g) 'no retired components'
    Check ($items.nemosand.requires.ktq -ceq '==2.14.0-r0.7.17' -and -not $items.ktq.requires.nemochonk -and
           $items.nemosand.requires.nemochonk -ceq '==2027.05.01-nemochonk' -and
           $items.mesh.requires.nemochonk -ceq $items.nemosand.requires.nemochonk -and
           $items.tp4lab.requires.nemochonk -ceq $items.nemosand.requires.nemochonk) 'only the dependent components pin the shared NemoChonk architecture'
    $before = Snapshot $P

    # -Inspect is local: an unreachable feed cannot affect it, and the switches are exclusive.
    $env:BRILLIANCE_UPDATE_API = 'http://127.0.0.1:9/releases'
    $r = Upd $P @('-Inspect')
    $insp = $null
    try { $insp = $r.Out | ConvertFrom-Json } catch { }
    Check ($r.Rc -eq 0 -and $insp -and $insp.version -eq '2027.05.01' -and $insp.components.status -eq 'contract' -and
           $insp.components.compatible -and $insp.components.items.PSObject.Properties['engine'] -and
           $insp.components.providers.radiance -ceq 'engine' -and $insp.components.providers.ktq -ceq 'ktq' -and
           @($insp.components.providers.PSObject.Properties).Count -eq 2 -and $insp.components.individual_updates -eq $false -and
           $insp.components.items.ktq.paths -eq $items.ktq.paths.Count -and $insp.components.items.pearcenator -and
           -not $insp.rollback.available) "flat -Inspect reports version and components offline:`n$($r.Out)"
    Check ((Snapshot $P) -eq $before) '-Inspect changes nothing'
    $expectedProducts = $m0.components.products | ConvertTo-Json -Depth 5 -Compress
    Check (@($insp.products.PSObject.Properties).Count -eq 4 -and
           $insp.products.diagnostics.requires.server -ceq '==2027.05.01' -and
           ($insp.products | ConvertTo-Json -Depth 5 -Compress) -ceq $expectedProducts) 'Full -Inspect reports all four product contracts'

    $cpuDir = Join-Path $tmp 'standalone cpu'
    New-Package $cpuDir '2027.05.01' -Components -Variant 'cpu' -SplitEngine
    $r = Upd $cpuDir @('-Verify')
    $cpuInfo = $r.Out | ConvertFrom-Json
    Check ($r.Rc -eq 0 -and $cpuInfo.components.providers.ktq -ceq 'ktq' -and
           $cpuInfo.components.items.ktq.paths -lt $items.ktq.paths.Count -and
           -not $cpuInfo.components.items.pearcenator) "CPU package omits GPU-only payloads:`n$($r.Out)"

    # Schema 1 used a shared home for KTQ with or without a provider map.
    $oldDir = Join-Path $tmp 'standalone combined'
    New-Package $oldDir '2027.05.01' -Components -Combined
    $old = ReadJson "$oldDir\MANIFEST.json"
    $r = Upd $oldDir @('-Verify')
    $oldInfo = $r.Out | ConvertFrom-Json
    Check ($r.Rc -eq 0 -and -not $oldInfo.PSObject.Properties['products'] -and
           $oldInfo.components.schema -eq 1 -and $oldInfo.components.providers.ktq -ceq 'ktq' -and
           $old.components.items.ktq.paths -ccontains 'share/radiance/kernels/ktqi.dll') "schema 1 with providers still verifies: $($r.Out)"
    $old.components = UpdComponentsBlock $old -Schema 1 -Legacy
    WriteText "$oldDir\MANIFEST.json" ($old | ConvertTo-Json -Depth 8)
    $r = Upd $oldDir @('-Verify')
    $oldInfo = $r.Out | ConvertFrom-Json
    Check ($r.Rc -eq 0 -and $oldInfo.components.items.ktq.paths -gt 0 -and
           -not $oldInfo.components.providers) "earlier schema 1 ownership still verifies:`n$($r.Out)"
    # Rehash mixed inventories so the layout check is decisive, even without a provider map.
    $old.files = UpdMap $old.files
    $old.files['share/radiance-ktq/kernels/ktqi.dll'] = $old.files['share/radiance/kernels/ktqi.dll']
    foreach ($legacy in $false, $true) {
      $old.components = UpdComponentsBlock $old -Schema 1 -Legacy:$legacy
      WriteText "$oldDir\MANIFEST.json" ($old | ConvertTo-Json -Depth 8)
      $r = Upd $oldDir @('-Inspect')
      Check ($r.Rc -eq 1 -and (Has $r.Out 'invalid provider path for schema 1')) "schema 1 refuses mixed homes (legacy=$legacy): $($r.Out)"
    }
    $original = [IO.File]::ReadAllText("$P\MANIFEST.json")
    foreach ($case in 'unknown schema', 'schema downgrade', 'mixed homes', 'missing map', 'null map', 'wrong provider',
                      'wrong pin', 'older KTQ', 'mixed tuple', 'unreviewed KTQ', 'extra provider version', 'wrong upstream', 'missing versions', 'missing dependency', 'retired files', 'CPU with GPU files') {
      $broken = ConvertFrom-Json $original
      $c = $broken.components
      switch ($case) {
        'unknown schema' { $c.schema = 3; $reason = 'unsupported components schema' }
        'schema downgrade' { $c.schema = 1; $reason = 'invalid provider path for schema 1' }
        'mixed homes' {
          $broken.files = UpdMap $broken.files
          $name = 'share/radiance-ktq/kernels/ktqi.dll'
          $broken.files[$script:combinedPaths[$name]] = $broken.files[$name]
          $broken.components = UpdComponentsBlock $broken
          $reason = 'invalid provider path for schema 2'
        }
        'missing map' { $c.PSObject.Properties.Remove('providers'); $reason = 'invalid components.providers mapping' }
        'null map' { $c.providers = $null; $reason = 'invalid components.providers mapping' }
        'wrong provider' { $c.providers.radiance = 'Engine'; $reason = 'invalid components.providers mapping' }
        'older KTQ' { $c.provider_versions.ktq = '2.13.0-r0.7.11'; $reason = 'unsupported provider versions' }
        'mixed tuple' { $c.provider_versions.ktq = '2.14.0-r0.7.15'; $reason = 'ktq version disagrees' }
        'unreviewed KTQ' {
          $c.provider_versions.ktq = '2.14.0-r0.7.16'
          $c.items.ktq.version = '2.14.0-r0.7.16'
          $c.items.nemosand.requires.ktq = '==2.14.0-r0.7.16'
          $reason = 'unsupported provider versions'
        }
        'extra provider version' { $c.provider_versions | Add-Member -NotePropertyName gguf -NotePropertyValue '0.1.4'; $reason = 'unsupported provider versions' }
        'wrong upstream' { $broken.upstream += '0'; $reason = 'unsupported Radiance upstream pin' }
        'missing versions' { $c.PSObject.Properties.Remove('provider_versions'); $reason = 'unsupported provider versions' }
        'wrong pin' { $c.items.ktq.version = '2.13.0-r0.7.13'; $reason = 'ktq version disagrees' }
        'missing dependency' {
          $c.items.nemosand.requires.PSObject.Properties.Remove('ktq')
          $reason = 'nemosand has invalid required dependencies'
        }
        'retired files' {
          $broken.files = UpdMap $broken.files
          $broken.files['share/radiance/quantizers/GGUFIMPORT.dll'] = $broken.files['serve.ps1']
          $broken.components = UpdComponentsBlock $broken
          $reason = 'invalid provider path for schema 2'
        }
        'CPU with GPU files' {
          $broken.package = $broken.package -replace '-full$', '-cpu'
          $broken.toolchain.gpu_targets = @()
          $reason = 'pearcenator payload mismatch'
        }
      }
      WriteText "$P\MANIFEST.json" ($broken | ConvertTo-Json -Depth 8)
      $r = Upd $P @('-Inspect')
      $failedInfo = $r.Out | ConvertFrom-Json
      Check ($r.Rc -eq 1 -and -not $failedInfo.components.compatible -and
             (Has ($failedInfo.components.problems -join ' ') $reason)) "provider contract refuses $case while offline:`n$($r.Out)"
    }
    WriteText "$P\MANIFEST.json" $original
    $r = Upd $P @('-Inspect', '-Verify')
    Check ($r.Rc -ne 0 -and $r.Out.Trim()) "exclusive -Inspect + -Verify is refused:`n$($r.Out)"
    $r = Upd $P @('-Inspect', '-Repair')
    Check ($r.Rc -ne 0 -and $r.Out.Trim()) "exclusive -Inspect + -Repair is refused:`n$($r.Out)"
    $r = Upd $P @('-Verify', '-Repair')
    Check ($r.Rc -ne 0 -and $r.Out.Trim()) "exclusive -Verify + -Repair is refused:`n$($r.Out)"
    $env:BRILLIANCE_UPDATE_API = $priorApi9

    # Extra user files are tolerated; missing and corrupt managed files are not.
    WriteText "$P\notes\todo.txt" "my notes`n"
    WriteText "$P\profiles\mine.yaml" "# my own profile`n"
    WriteText "$P\radiance-alpha.log" "my log`n"
    $user = @{}
    foreach ($u in 'notes\todo.txt', 'profiles\mine.yaml', 'radiance-alpha.log') { $user[$u] = (Sha (Join-Path $P $u)) }
    $r = Upd $P @('-Verify')
    Check ($r.Rc -eq 0) "flat -Verify accepts clean managed files and ignores extra user files:`n$($r.Out)"
    $verified = $r.Out | ConvertFrom-Json
    Check (($verified.products | ConvertTo-Json -Depth 5 -Compress) -ceq $expectedProducts) 'Full -Verify reports the same product contracts'
    WriteText "$P\runtime\brt\extra.dll" 'unexpected'
    $r = Upd $P @('-Verify')
    Check ($r.Rc -eq 1 -and (Has $r.Out 'runtime/brt/extra.dll')) 'extra files are forbidden inside the private runtime'
    [IO.File]::Delete("$P\runtime\brt\extra.dll")
    $receipt = Join-Path $P $m0.components.products.desktop.manifest
    $originalReceipt = [IO.File]::ReadAllBytes($receipt)
    WriteText $receipt 'damaged receipt'
    $r = Upd $P @('-Verify')
    Check ($r.Rc -eq 1 -and ($r.Out | ConvertFrom-Json).corrupt.path -ccontains $m0.components.products.desktop.manifest) 'flat -Verify checks the product receipt hash'
    [IO.File]::WriteAllBytes($receipt, $originalReceipt)
    Remove-Item -LiteralPath "$P\engine\model_plugins.py"
    $afterMissing = Snapshot $P
    $r = Upd $P @('-Verify')
    Check ($r.Rc -eq 1 -and $r.Out.Trim() -and (Snapshot $P) -eq $afterMissing) "flat -Verify refuses a missing managed file:`n$($r.Out)"
    WriteText "$P\engine\model_plugins.py" "corrupt plugin`n"
    WriteText "$P\bin\radiance.exe" 'corrupt radiance'
    WriteText "$P\tools\upi\upi.exe" 'corrupt agent'
    WriteText "$P\share\radiance\architectures\ernie55.dll" 'corrupt stock architecture'
    Remove-Item -LiteralPath "$P\share\radiance-ktq\kernels\ktqi.dll"
    $r = Upd $P @('-Verify')
    Check ($r.Rc -eq 1 -and $r.Out.Trim()) "flat -Verify refuses corrupt managed files:`n$($r.Out)"
    WriteText "$P\notes\todo.txt" "my notes, edited`n"
    $user['notes\todo.txt'] = (Sha "$P\notes\todo.txt")
    $afterCorrupt = Snapshot $P
    $r = Upd $P @('-Verify')
    Check ($r.Rc -eq 1) '-Verify still refuses corrupt managed files when a user file also changed'

    # Busy refusal, then repair of the exact installed version (not the newer release in the feed).
    $env:BRILLIANCE_UPDATE_TEST_PROCS = "4242|$P\bin\radiance.exe"
    $r = Upd $P @('-Repair')
    Check ($r.Rc -eq 1 -and (Has $r.Out 'is running') -and (Snapshot $P) -eq $afterCorrupt) "flat -Repair refuses while a server from this install is running:`n$($r.Out)"
    $env:BRILLIANCE_UPDATE_TEST_PROCS = 'none'
    $r = Upd $P @('-Repair')
    Check ($r.Rc -eq 0 -and $r.Out.Trim()) "flat -Repair restores the installed release from the feed:`n$($r.Out)"
    $m1 = ReadJson "$P\MANIFEST.json"
    $userOk = $true
    foreach ($k in $user.Keys) { $p2 = Join-Path $P $k; if (-not (Test-Path -LiteralPath $p2 -PathType Leaf) -or (Sha $p2) -ne $user[$k]) { $userOk = $false } }
    Check ((UpdManagedDiff $P $m1).Count -eq 0 -and (UpdSameFiles $m1.files $m0.files)) 'every managed file matches the installed release checksums and file list after -Repair'
    Check ($userOk -and -not (Test-Path "$P\versions") -and -not (Test-Path "$P\.update-tmp")) 'flat -Repair keeps user/custom files byte-identical and creates no versions\ or .update-tmp'
    Check ((Has $r.Out 'SHA-256') -or (Has $r.Out 'sha256')) "flat -Repair reports checksum verification:`n$($r.Out)"

    # Wrong ZIP checksum, absent .sha256, wrong identity or file list: refuse without changing anything.
    Remove-Item -LiteralPath "$P\tools\serve-bg.ps1"
    $damaged = Snapshot $P
    Set-RepairFeed @{BadSha = $true}
    $r = Upd $P @('-Repair')
    Check ($r.Rc -eq 1 -and (Has $r.Out '.sha256 says') -and (Snapshot $P) -eq $damaged) "flat -Repair refuses a wrong ZIP checksum:`n$($r.Out)"
    Set-RepairFeed @{NoSha = $true}
    $r = Upd $P @('-Repair')
    Check ($r.Rc -eq 1 -and $r.Out.Trim() -and (Snapshot $P) -eq $damaged) "flat -Repair refuses a release without .sha256:`n$($r.Out)"
    Set-RepairFeed @{ClaimVer = '2027.05.99'}
    $r = Upd $P @('-Repair')
    Check ($r.Rc -eq 1 -and (Has $r.Out "MANIFEST.json says version") -and (Snapshot $P) -eq $damaged) "flat -Repair refuses a ZIP with the wrong installed identity:`n$($r.Out)"
    Set-RepairFeed @{Tag = 'v2027.05.99'}
    $r = Upd $P @('-Repair')
    Check ($r.Rc -eq 1 -and $r.Out.Trim() -and (Snapshot $P) -eq $damaged) "flat -Repair refuses a feed with no release for the installed version:`n$($r.Out)"
    Set-RepairFeed @{Variant = 'cpu'}
    $r = Upd $P @('-Repair')
    Check ($r.Rc -eq 1 -and $r.Out.Trim() -and (Snapshot $P) -eq $damaged) "flat -Repair refuses a different variant:`n$($r.Out)"
    Set-RepairFeed @{OmitFiles = @('profiles\beta.yaml')}
    $omitStage = $script:stagedAssets['Brilliance-2027.05.01-abcdef1-win64-full.zip']
    $omitMan = ReadJson (Join-Path $omitStage 'MANIFEST.json')
    Check (-not (Test-Path -LiteralPath (Join-Path $omitStage 'profiles\beta.yaml') -PathType Leaf) -and
           $null -eq $omitMan.files.PSObject.Properties['profiles/beta.yaml']) 'the differing-ZIP fixture actually omits profiles/beta.yaml'
    $r = Upd $P @('-Repair')
    Check ($r.Rc -eq 1 -and $r.Out.Trim() -and (Snapshot $P) -eq $damaged) "flat -Repair refuses a ZIP whose file list differs from the installed manifest:`n$($r.Out)"
    Set-RepairFeed @{BadComponents = $true}
    $r = Upd $P @('-Repair')
    Check ($r.Rc -eq 1 -and (Has $r.Out 'components.providers') -and (Snapshot $P) -eq $damaged) "flat -Repair refuses remapped providers in the feed ZIP:`n$($r.Out)"

    # Invalid components in the installed manifest fail closed on -Verify, -Repair and -Update.
    Set-RepairFeed @{}
    $origText = [IO.File]::ReadAllText("$P\MANIFEST.json", [Text.Encoding]::UTF8)
    $tampered = ReadJson "$P\MANIFEST.json"
    $tampered.components.individual_updates = $true
    [IO.File]::WriteAllText("$P\MANIFEST.json", ($tampered | ConvertTo-Json -Depth 8), $utf8)
    $badSnap = Snapshot $P
    $r = Upd $P @('-Verify')
    Check ($r.Rc -eq 1 -and $r.Out.Trim() -and (Snapshot $P) -eq $badSnap) "flat -Verify fails closed on a component contract with individual updates enabled:`n$($r.Out)"
    $r = Upd $P @('-Repair')
    Check ($r.Rc -eq 1 -and $r.Out.Trim() -and (Snapshot $P) -eq $badSnap) "flat -Repair fails closed on an invalid installed component contract:`n$($r.Out)"
    $r = Run "$P\serve.ps1" @('-Update')
    Check ($r.Rc -eq 1 -and $r.Out.Trim() -and (Snapshot $P) -eq $badSnap) "-Update fails closed on an invalid installed component contract:`n$($r.Out)"
    [IO.File]::WriteAllText("$P\MANIFEST.json", $origText, $utf8)
    $r = Upd $P @('-Repair')
    Check ($r.Rc -eq 0 -and (UpdManagedDiff $P (ReadJson "$P\MANIFEST.json")).Count -eq 0) "flat -Repair recovers once the valid installed contract is restored:`n$($r.Out)"

    # -Update fails closed on invalid components in a candidate release, then converts to versioned.
    $clean = Snapshot $P
    $script:releases = @()
    Add-Release '2027.05.02' -Components -MutateManifest {
      param($m, $stage)
      $m.files = UpdMap $m.files
      foreach ($product in $m.components.products.PSObject.Properties) {
        $m.files.Remove($product.Value.manifest)
        [IO.File]::Delete((Join-Path $stage $product.Value.manifest))
      }
      $m.components = UpdComponentsBlock $m
    }
    $r = Upd $P @()
    Check ($r.Rc -eq 1 -and (Has $r.Out 'missing components.products contract') -and
           (Snapshot $P) -eq $clean) "an upgrade cannot discard the product inventory: $($r.Out)"
    $script:releases = @(); Add-Release '2027.05.02' -Components -BundledAcp
    $r = Upd $P @()
    Check ($r.Rc -eq 1 -and (Has $r.Out 'missing upi contract') -and (Snapshot $P) -eq $clean) 'an upgrade cannot replace upi with Goose'
    foreach ($retired in $false, $true) {
      $script:releases = @(); Add-Release '2027.05.02' -Retired:$retired
      $r = Run "$P\serve.ps1" @('-Update')
      $reason = if ($retired) { 'retired provider files' } else { 'missing components contract' }
      Check ($r.Rc -eq 1 -and (Has $r.Out $reason) -and (Snapshot $P) -eq $clean) "refused $reason without modifying the installation"
    }
    $script:releases = @(); Add-Release '2027.05.02' -Components -BadComponents
    $r = Run "$P\serve.ps1" @('-Update')
    Check ($r.Rc -eq 1 -and (Has $r.Out 'components.providers') -and (Snapshot $P) -eq $clean -and -not (Test-Path "$P\versions")) "-Update refuses a candidate release with remapped providers:`n$($r.Out)"
    $script:releases = @(); Add-Release '2027.05.02' -Components
    $r = Run "$P\serve.ps1" @('-Update')
    Check ($r.Rc -eq 0 -and (LinkTarget "$P\current") -eq "$P\versions\2027.05.02") "a valid component-contract update converts to versioned:`n$($r.Out)"
    $active = Join-Path $P 'current'
    $target = "$P\versions\2027.05.02"
    $mActive = ReadJson "$active\MANIFEST.json"
    $r = Upd $active @('-Inspect')
    $inspV = $null
    try { $inspV = $r.Out | ConvertFrom-Json } catch { }
    Check ($r.Rc -eq 0 -and $inspV -and $inspV.version -eq '2027.05.02' -and $inspV.components.compatible -and
           $inspV.rollback.available -and $inspV.rollback.version -eq '2027.05.01' -and
           $inspV.current_link -eq $target) "versioned -Inspect reports the active version and rollback through the junction:`n$($r.Out)"
    $r = Upd $active @('-Verify')
    Check ($r.Rc -eq 0) "versioned -Verify accepts the clean active version:`n$($r.Out)"
    $userV = @{}
    foreach ($u in "$P\notes\todo.txt", "$P\radiance-alpha.log", "$P\user\profiles\mine.yaml") { $userV[$u] = (Sha $u) }
    Remove-Item -LiteralPath "$active\engine\model_header.py"
    WriteText "$active\libexec\brilliance\package.tsv" "corrupt activation`n"
    $vBad = Snapshot $target
    $r = Upd $active @('-Verify')
    Check ($r.Rc -eq 1 -and $r.Out.Trim() -and (Snapshot $target) -eq $vBad) "versioned -Verify refuses missing and corrupt managed files:`n$($r.Out)"
    $env:BRILLIANCE_UPDATE_TEST_PROCS = "4242|$target\bin\radiance.exe"
    $r = Upd $active @('-Repair')
    Check ($r.Rc -eq 1 -and (Has $r.Out 'is running') -and (Snapshot $target) -eq $vBad) "versioned -Repair refuses a running server by its real path:`n$($r.Out)"
    $env:BRILLIANCE_UPDATE_TEST_PROCS = 'none'
    $r = Upd $active @('-Repair')
    Check ($r.Rc -eq 0) "versioned -Repair restores the active release through the junction:`n$($r.Out)"
    $mActiveNow = ReadJson "$target\MANIFEST.json"
    $userVOk = $true
    foreach ($k in $userV.Keys) { if (-not (Test-Path -LiteralPath $k -PathType Leaf) -or (Sha $k) -ne $userV[$k]) { $userVOk = $false } }
    Check ((UpdManagedDiff $target $mActiveNow).Count -eq 0 -and (UpdSameFiles $mActiveNow.files $mActive.files)) 'versioned -Repair restores exact installed checksums and file list'
    Check ($userVOk -and (LinkTarget "$P\current") -eq $target -and (ReadJson "$P\update-state.json").active -eq '2027.05.02') 'versioned -Repair keeps user files, the junction and update state'

    # Versioned wrong ZIP/identity refusals, then recovery.
    Remove-Item -LiteralPath "$active\tools\stop-server.ps1"
    $vDamaged = Snapshot $target
    $script:releases = @(); Add-Release '2027.05.02' -Components -BadSha
    $r = Upd $active @('-Repair')
    Check ($r.Rc -eq 1 -and (Snapshot $target) -eq $vDamaged) "versioned -Repair refuses a wrong ZIP checksum:`n$($r.Out)"
    $script:releases = @(); Add-Release '2027.05.02' -Components -ClaimVer '2027.05.99'
    $r = Upd $active @('-Repair')
    Check ($r.Rc -eq 1 -and (Snapshot $target) -eq $vDamaged) "versioned -Repair refuses a wrong package identity:`n$($r.Out)"
    $script:releases = @(); Add-Release '2027.05.02' -Components
    $r = Upd $active @('-Repair')
    Check ($r.Rc -eq 0 -and (UpdManagedDiff $target (ReadJson "$target\MANIFEST.json")).Count -eq 0) "versioned -Repair recovers after the refusals:`n$($r.Out)"

    # -Rollback fails closed on an invalid component contract in the previous version.
    $prevMf = "$P\versions\2027.05.01\MANIFEST.json"
    $origPrev = [IO.File]::ReadAllText($prevMf, [Text.Encoding]::UTF8)
    $badPrev = ReadJson $prevMf
    $badPrev.components.items.mesh.requires.nemochonk = '==2027.05.02-nemochonk'
    [IO.File]::WriteAllText($prevMf, ($badPrev | ConvertTo-Json -Depth 8), $utf8)
    $r = Run "$P\serve.ps1" @('-Update', '-Rollback')
    Check ($r.Rc -eq 1 -and (Has $r.Out 'mesh has invalid required dependencies') -and (LinkTarget "$P\current") -eq $target) "-Rollback refuses an invalid Mesh dependency in the previous version:`n$($r.Out)"
    [IO.File]::WriteAllText($prevMf, $origPrev, $utf8)

    # Original legacy behavior: a MANIFEST.json without a components block still inspects, verifies,
    # repairs from its exact release, updates and rolls back.
    $L = Join-Path $tmp 'standalone legacy'
    # Repair compares the complete file list. Match the feed's explicit
    # Full layout (including BRT), still without a components contract.
    New-Package $L '2027.06.01' -Edition full
    $script:releases = @(); Add-Release '2027.06.01'; Add-Release '2027.06.02'
    $mL = ReadJson "$L\MANIFEST.json"
    Check ($null -eq $mL.PSObject.Properties['components']) 'the legacy fixture has no components block'
    WriteText "$L\notes\todo.txt" "legacy notes`n"
    $legacyNote = (Sha "$L\notes\todo.txt")
    $r = Upd $L @('-Inspect')
    Check ($r.Rc -eq 0 -and (Has $r.Out '2027.06.01')) "legacy -Inspect reports the installed version:`n$($r.Out)"
    $r = Upd $L @('-Verify')
    Check ($r.Rc -eq 0) "legacy -Verify accepts a clean package and ignores user files:`n$($r.Out)"
    WriteText "$L\bin\radiance.exe" 'corrupt legacy radiance'
    $legacyBad = Snapshot $L
    $r = Upd $L @('-Verify')
    Check ($r.Rc -eq 1 -and (Snapshot $L) -eq $legacyBad) "legacy -Verify refuses a corrupt managed file:`n$($r.Out)"
    $env:BRILLIANCE_UPDATE_TEST_PROCS = "4242|$L\bin\radiance.exe"
    $r = Upd $L @('-Repair')
    Check ($r.Rc -eq 1 -and (Has $r.Out 'is running') -and (Snapshot $L) -eq $legacyBad) "legacy -Repair refuses a running server:`n$($r.Out)"
    $env:BRILLIANCE_UPDATE_TEST_PROCS = 'none'
    $r = Upd $L @('-Repair')
    Check ($r.Rc -eq 0 -and (UpdManagedDiff $L (ReadJson "$L\MANIFEST.json")).Count -eq 0 -and
           (Sha "$L\notes\todo.txt") -eq $legacyNote) "legacy -Repair restores the exact installed release and keeps user files:`n$($r.Out)"
    $r = Run "$L\serve.ps1" @('-Update')
    Check ($r.Rc -eq 0 -and (LinkTarget "$L\current") -eq "$L\versions\2027.06.02") "a legacy package updates to a legacy release:`n$($r.Out)"
    $r = Run "$L\serve.ps1" @('-Update', '-Rollback')
    Check ($r.Rc -eq 0 -and (LinkTarget "$L\current") -eq "$L\versions\2027.06.01") "a legacy versioned install rolls back:`n$($r.Out)"
  } finally {
    $script:releases = $priorRel9
    $env:BRILLIANCE_UPDATE_API = $priorApi9
    $env:BRILLIANCE_UPDATE_TEST_PROCS = 'none'
  }

}

function Test-ElevatedFeed {
  # ============================================================== elevated, with an inherited feed
  # update.ps1's own functions in a process of their own, with Test-UpdElevated answering yes and the
  # download served from files by its address, after the script's own check of that address. Nothing
  # is elevated and nothing reaches the network. The inherited variables name a feed of this user's
  # with a higher version, and a server that would refuse the update.
  $driver = Join-Path $tmp 'elevated.ps1'
  WriteText $driver @'
param([string]$Script, [string]$Package, [string]$Map, [string]$Asked)
$ErrorActionPreference = 'Stop'
$ast = [Management.Automation.Language.Parser]::ParseFile($Script, [ref]$null, [ref]$null)
$keep = @($ast.EndBlock.Statements | Where-Object {
  $_ -is [Management.Automation.Language.FunctionDefinitionAst] -or $_ -is [Management.Automation.Language.AssignmentStatementAst] })
. ([scriptblock]::Create((($keep | ForEach-Object { $_.Extent.Text }) -join "`n")))
function Test-UpdElevated { return $true }
function Get-CimInstance { }
$served = ConvertFrom-Json ([IO.File]::ReadAllText($Map))
function Invoke-UpdGet([string]$uri, [string]$outFile, [int]$timeoutS) {
  [IO.File]::AppendAllText($Asked, "$uri`n")
  Assert-UpdSource $uri
  $file = $served.$uri
  if (-not $file) { throw "not served: $uri" }
  if (-not $outFile) { return [IO.File]::ReadAllText($file) }
  [IO.File]::Copy($file, $outFile, $true)
}
try { Invoke-UpdUpdate (Get-UpdLayout $Package) } catch { Write-Host "update: $($_.Exception.Message)"; exit 1 }
'@
  $official = 'https://api.github.com/repos/adamczhang/Brilliance/releases?per_page=30'
  # GitHub's list, as this test serves it: the releases made so far with their addresses on GitHub.
  # -AssetsAt puts the assets somewhere else.
  function Save-Official([string]$AssetsAt = 'https://github.com/adamczhang/Brilliance/releases/download', [switch]$NoDigest) {
    $map = [ordered]@{}
    $list = @(foreach ($r in $script:releases) {
      $assets = @(foreach ($a in $r.assets) {
        $url = "$AssetsAt/$($r.tag_name)/$($a.name)"
        $map[$url] = ([Uri]$a.browser_download_url).LocalPath
        $asset = [ordered]@{ name = $a.name; size = $a.size; browser_download_url = $url }
        if (-not $NoDigest) { $asset.digest = "sha256:$((Get-FileHash -LiteralPath $map[$url] -Algorithm SHA256).Hash)" }
        $asset
      })
      [ordered]@{ tag_name = $r.tag_name; draft = $false; prerelease = $r.prerelease; html_url = $r.html_url; assets = $assets }
    })
    $file = Join-Path $tmp 'official.json'
    WriteText $file (ConvertTo-Json $list -Depth 6)
    $map[$official] = $file
    WriteText (Join-Path $tmp 'map.json') (ConvertTo-Json $map)
  }
  $asked = Join-Path $tmp 'asked.txt'
  function RunElevated([string]$pkg) {
    [IO.File]::WriteAllText($asked, '')
    return (Run $driver @('-Script', (Join-Path $win 'libexec\update.ps1'), '-Package', $pkg, '-Map', (Join-Path $tmp 'map.json'), '-Asked', $asked))
  }
  $E = Join-Path $tmp 'elevated pkg'
  New-Package $E '0.4.6'
  $before = Snapshot $E
  $script:releases = @(); Add-Release '0.4.7' -BadSha; Save-Official
  # The user's feed: 0.9.9, which must never be asked for.
  $script:releases = @(); Add-Release '0.9.9'
  $env:BRILLIANCE_UPDATE_TEST_PROCS = "4242|$E\bin\radiance.exe"
  $r = Run "$E\serve.ps1" @('-Update', '-WhatIf')
  Check ($r.Rc -eq 0 -and (Has $r.Out '0.4.6 -> 0.9.9')) "without elevation the test feed counts:`n$($r.Out)"
  $r = RunElevated $E
  Check ($r.Rc -eq 1 -and (Has $r.Out "the release's .sha256 says") -and (Snapshot $E) -eq $before -and -not (Test-Path "$E\versions")) "elevated: an invalid package is refused before anything is installed:`n$($r.Out)"
  Check ((Has $r.Out 'ignored here') -and -not (Has $r.Out '0.9.9')) "elevated: the inherited feed is named as ignored and has no effect:`n$($r.Out)"
  $script:releases = @(); Add-Release '0.4.7'; Save-Official 'https://example.invalid/adamczhang'
  $r = RunElevated $E
  Check ($r.Rc -eq 1 -and (Has $r.Out 'is not an https address on GitHub') -and -not (Test-Path "$E\versions")) "elevated: an asset from another host is refused:`n$($r.Out)"
  Save-Official 'http://github.com/adamczhang/Brilliance/releases/download'
  $r = RunElevated $E
  Check ($r.Rc -eq 1 -and (Has $r.Out 'is not an https address on GitHub') -and -not (Test-Path "$E\versions")) "elevated: an asset without https is refused:`n$($r.Out)"
  Save-Official -NoDigest
  $r = RunElevated $E
  Check ($r.Rc -eq 1 -and (Has $r.Out 'require GitHub') -and -not (Test-Path "$E\versions")) "elevated: no asset digest refused:`n$($r.Out)"
  Save-Official
  $script:releases = @(); Add-Release '0.9.9'
  $r = RunElevated $E
  Check ($r.Rc -eq 0 -and (ReadJson "$E\current\MANIFEST.json").brilliance -eq '0.4.7') "elevated: GitHub's package is installed, whatever the inherited variables say:`n$($r.Out)"
  $urls = @([IO.File]::ReadAllLines($asked) | Where-Object { $_ })
  Check ($urls.Count -eq 3 -and $urls[0] -eq $official -and -not @($urls | Where-Object { $_ -notlike 'https://*github.com/*' }).Count) "elevated: only GitHub is asked: $($urls -join ', ')"
  $env:BRILLIANCE_UPDATE_TEST_PROCS = 'none'
}

try {
  if ($Part -ne 'Repair') { Test-Upgrade }
  if ($Part -ne 'Upgrade') { Test-Repair }
  if ($Part -ne 'Repair') { Test-ElevatedFeed }
} finally {
  foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
  # Junctions are unlinked before the folder goes, so nothing is deleted through one.
  foreach ($l in @(Get-ChildItem -LiteralPath $tmp -Recurse -Force -Attributes ReparsePoint -ErrorAction SilentlyContinue)) {
    try { [IO.Directory]::Delete($l.FullName, $false) } catch { }
  }
  if ($script:failed -eq 0) { Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue }
  else { Write-Host "  (kept $tmp)" }
}
if ($script:failed) { Write-Host "update_test: $($script:failed) of $($script:checks) checks failed"; exit 1 }
Write-Host "update_test: all $($script:checks) checks passed"
exit 0
