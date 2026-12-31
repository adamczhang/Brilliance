#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance whole-package updates and explicit notices for Updater.exe and serve.ps1 -Update.

.DESCRIPTION
    serve.ps1 -Update                    the newest release on your channel (stable by default)
    serve.ps1 -Update -Prerelease        pre-releases too, this once
    serve.ps1 -Update -Channel prerelease   save the channel in user\settings.json, then update
    serve.ps1 -Update -WhatIf            say what an update would do; change nothing
    serve.ps1 -Update -Rollback          switch back to the previous version
  update.ps1 -PackageDir <package> -Inspect    local read-only component and rollback summary (JSON)
  update.ps1 -PackageDir <package> -Verify     local read-only managed file check (JSON)
  update.ps1 -PackageDir <package> -Repair     restore managed files from the exact installed release
  update.ps1 -PackageDir <package> -StableFullMigration    install stable Full without changing settings

  THE LAYOUT. An install root R holds each version whole and a switch:
      R\versions\<version>\    a package, exactly as its ZIP unpacks
      R\current                a junction to the active version's folder
      R\serve.ps1              runs current\serve.ps1 with the same arguments
      R\bin, R\tools, R\libexec, R\share   junctions to current\bin, ... (the paths the docs name)
      R\user\                  yours: profiles\ (searched before the packaged ones), settings.json
      R\update-state.json      the active and previous versions
  Anything else you keep in R (logs, notes) stays where it is. Models are not in R at all.

  AN UPDATE. The release list comes from GitHub's API (unauthenticated; one request), the newest
  release on the channel is compared with this version, and a newer one is fetched: its ZIP and
  the .sha256 published beside it, the ZIP checked against that (and against GitHub's own digest
  when it gives one, required when elevated) before anything is unpacked. No .sha256, or a mismatch: refused. The ZIP is
  unpacked into R\.update-tmp, its layout and every file's hash checked against its MANIFEST.json,
  then moved to R\versions\<version>, and current switched to it: a new junction is made beside it
  and renamed over (current -> current.old, current.new -> current). Interrupted anywhere, the old
  version keeps running (R\serve.ps1 falls back to current.old), and the next -Update puts the
  switch back to the version update-state.json names. The active and the previous version are
  kept; older ones are deleted.

  THE FIRST UPDATE OF AN UNZIPPED FOLDER (no versions\ yet). The folder becomes the root. Every file
  is compared with the folder's MANIFEST.json: files that are not in it, or differ from it, are
  yours. Your profiles (new or edited) are copied to user\profiles; the package's files are copied
  to versions\<this version> (so -Rollback can return to it) and checked; the new version is
  fetched as above. Until the switch -- serve.ps1 replaced by the small one that runs current\ --
  the folder works as before. Then the package's own files that you did not change are deleted
  from the folder, and bin, tools, libexec and share become junctions. What you changed is kept and
  named (an edited serve.ps1 as serve.ps1.yours; a package folder still holding files of yours is
  renamed <name>.yours).

  NEVER WITH A SERVER RUNNING. A radiance.exe started from under R (by any path to it, a junction
  included), or a service whose program is under R, refuses the update; nothing is ever ended.

  THE NOTICE. Updater.exe -Notice waits for a refresh if the cache is older than a day,
  then prints one line if a newer release is available. Network failures are recorded and
  silent. BRILLIANCE_NO_UPDATE_CHECK=1 or "update_check": false in user\settings.json turns both
  off. Nothing is ever downloaded unasked.

  EDITIONS. Full (including older packages without an edition) uses win64-full.
  Server uses win64-server. Each edition has its own notice cache. The plain win64 ZIP
  is reserved for legacy updaters. A switch, rollback or repair cannot change editions.
  Server requires the schema 2 contract and omits the Desktop stack.

  A VARIANT PACKAGE (MANIFEST.json's "variant": a separate ZIP built for another GPU target)
  updates only from the release asset with the same suffix,
  Brilliance-<version>-<commit>-win64-<variant>.zip, and keeps its own check cache
  (update-check-<variant>.json); a downloaded package of another variant is refused, and the normal
  package never takes a variant's. No variant is built today: from 0.4.5 one package carries GPU code
  for gfx1201 and gfx1200 (the gfx1200 preview ZIP this was made for was never published). The
  logic stays for any later per-target package; for the normal package it changes nothing.
  For tests: BRILLIANCE_UPDATE_API names the release list (a file: URI works), and
  BRILLIANCE_UPDATE_TEST_PROCS stands in for the running processes ("none", or pid|path;... with
  path ? for one whose path cannot be read). An elevated process ignores both: it takes the release
  list from GitHub only and looks at the real processes, whatever environment it inherited.

  INSPECT, VERIFY AND REPAIR. The standalone Updater.exe calls this script directly for a local
  read-only summary (-Inspect), a local read-only check of managed file hashes (-Verify; extra user
  files are tolerated), and a full-install repair (-Repair). -Repair replaces only managed files,
  only from the exact installed release ZIP on the official feed (checksum, variant, source/build
  and file manifest all checked first), refuses running servers, unsafe paths, links and hardlinks,
  backs up changed managed files under user\repair-backup, and undoes any partial replace on error.
  No independent component updates: an incompatible components block fails closed on verify, repair,
  upgrade and rollback. Legacy MANIFEST.json files without a components block keep working.

  Windows PowerShell 5.1 compatible; ASCII only.
#>
[CmdletBinding()]
param(
  [string]$PackageDir = '',
  [switch]$Rollback,
  [switch]$Prerelease,
  [string]$Channel = '',
  [switch]$WhatIf,
  [switch]$Notice,
  [switch]$StartRefresh,
  [switch]$WaitRefresh,
  [switch]$Refresh,
  [switch]$Inspect,
  [switch]$Verify,
  [switch]$Repair,
  [switch]$StableFullMigration
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$UpdRepo = 'adamczhang/Brilliance'
$UpdApi = "https://api.github.com/repos/$UpdRepo/releases?per_page=30"
$UpdAgent = 'Brilliance-updater'
$UpdRootLinks = @('bin', 'tools', 'libexec', 'share', 'docs')
$UpdFrontDoors = @('Brilliance Desktop.exe', 'Brilliance Server.cmd', 'Updater.exe')
# Root Updater.exe is a front door for whole-product updates: publish it when a package ships
# it, and retain an existing root Updater.exe untouched (it may be the in-use updater running
# this update, and Windows cannot replace a running executable). Older ZIPs without it work.
$UpdSchedulerFiles = @('dashboard/goose_runtime_contract.py', 'dashboard/goose_scheduler_runtime.py', 'dashboard/goose_scheduler_relay.py',
                       'tools/goose/goose.exe', 'tools/goose/LICENSE.txt', 'tools/goose/msvcp140.dll',
                       'tools/goose/vcruntime140.dll', 'tools/goose/vcruntime140_1.dll')
$Utf8 = New-Object Text.UTF8Encoding($false)
$RP = [IO.FileAttributes]::ReparsePoint
$DirA = [IO.FileAttributes]::Directory
# BEGIN generated component policy
# From win/engine/components.py via win/tools/update_policy.py --write. Do not edit.
$UpdCompContracts = @{
  'engine_api' = 1
  'catalog_schema' = 1
  'abi' = @{
  'rad_abi' = 54
  'brl_plugin_abi' = 2
}
}
$UpdCompCore = @('engine', 'desktop', 'updater', 'catalog', 'python', 'ktq', 'betterbench', 'ffmpeg', 'upi')
$UpdGooseCore = @('engine', 'desktop', 'updater', 'catalog', 'python', 'ktq', 'betterbench', 'ffmpeg', 'goose')
$UpdUpiExe = 'tools/upi/upi.exe'
$UpdGoosePath = '^(?:tools/goose/|dashboard/goose|docs/DEEPSEEK-COMPUTER-USE\.md$)'
$UpdVerifiedModels = 'libexec/brilliance/verified-models.json'
$UpdCompFamilies = @('opencast', 'looper', 'qwen4', 'ernie55', 'mesh', 'tp4lab')
$UpdProviders = @{
  'radiance' = 'engine'
  'ktq' = 'ktq'
}
$UpdRadiancePin = 'radiance v2.14.0 9de96b5faed138c869a36611e8f269d229454c4c'
$UpdProviderVersions = @{
  'radiance' = '2.14.0'
  'ktq' = '2.14.0-r0.7.17'
}
$UpdPriorProviderVersions = @{
  'radiance' = '2.14.0'
  'ktq' = '2.14.0-r0.7.15'
}
$UpdVersions = @{
  'upi' = '0.5.15'
  'goose' = '1.62.0'
  'catalog' = '1.0.0'
}
$UpdLegacyIds = @('engine', 'desktop', 'updater', 'catalog', 'python', 'ktq', 'betterbench', 'ffmpeg', 'goose', 'opencast', 'looper', 'qwen4', 'ernie55', 'mesh', 'tp4lab')
$UpdFamilyIds = @('opencast', 'looper', 'qwen4', 'ernie55', 'mesh', 'tp4lab', 'nemochonk', 'nemosand', 'nemotronnano', 'pearcenator')
$UpdCompCompat = @{
  'engine' = @('engine_api', 'catalog_schema', 'abi')
  'desktop' = @('engine_api')
  'updater' = @('engine_api')
  'catalog' = @('catalog_schema', 'engine_api')
  'python' = @('engine_api')
  'ktq' = @('engine_api', 'abi')
  'betterbench' = @('engine_api')
  'ffmpeg' = @('engine_api')
  'upi' = @('engine_api')
  'goose' = @('engine_api')
  'opencast' = @('engine_api', 'abi')
  'looper' = @('engine_api', 'abi')
  'qwen4' = @('engine_api', 'abi')
  'ernie55' = @('engine_api', 'abi')
  'mesh' = @('engine_api', 'abi')
  'tp4lab' = @('engine_api', 'abi')
  'nemochonk' = @('engine_api', 'abi')
  'nemosand' = @('engine_api', 'abi')
  'nemotronnano' = @('engine_api', 'abi')
  'pearcenator' = @('engine_api', 'abi')
}
$UpdCompEssential = @{
  'engine' = @('bin/radiance.exe', 'serve.ps1')
  'desktop' = @('Brilliance Desktop.exe', 'dashboard/dashboard.py')
  'updater' = @('Updater.exe', 'libexec/brilliance/update.ps1')
  'catalog' = @('profiles/catalog.json')
  'python' = @('runtime/python/python.exe')
  'ktq' = @('share/radiance-ktq/architectures/qwen4_ktq.dll')
  'betterbench' = @('runtime/python/Lib/site-packages/betterbench/__init__.py')
  'ffmpeg' = @('bin/avcodec-62.dll')
  'upi' = @('tools/upi/upi.exe', 'tools/upi/LICENSE.txt')
  'goose' = @('tools/goose/goose-acp.exe')
}
$UpdShared = @{
  'nemosand' = @('ktq', 'nemochonk')
  'mesh' = @('nemochonk')
  'tp4lab' = @('nemochonk')
}
$UpdTargets = @('gfx1201', 'gfx1200')
$UpdExact = @{
  'Brilliance Desktop.exe' = 'desktop'
  'Updater.exe' = 'updater'
  'bin/BrillianceDashboard.exe' = 'desktop'
  'bin/WebView2Loader.dll' = 'desktop'
  'libexec/brilliance/model-catalog.json' = 'catalog'
  'libexec/brilliance/recommended.json' = 'catalog'
  'libexec/brilliance/repo-aliases.json' = 'catalog'
  'libexec/brilliance/update.ps1' = 'updater'
  'share/doc/radiance/third_party/WebView2.LICENSE.txt' = 'desktop'
  'share/doc/radiance/third_party/WebView2.NOTICE.txt' = 'desktop'
  'share/doc/radiance/third_party/betterbench.LICENSE' = 'betterbench'
  'share/doc/radiance/third_party/ffmpeg.LICENSE.txt' = 'ffmpeg'
  'share/doc/radiance/third_party/ffmpeg.SOURCE' = 'ffmpeg'
  'share/doc/radiance/third_party/numpy.LICENSE.txt' = 'betterbench'
  'tools/dashboard.ps1' = 'desktop'
}
$UpdPrefixes = [ordered]@{
  'dashboard/' = 'desktop'
  'profiles/' = 'catalog'
  'runtime/python/Lib/site-packages/betterbench/' = 'betterbench'
  'runtime/python/Lib/site-packages/numpy/' = 'betterbench'
  'runtime/python/Lib/site-packages/numpy.libs/' = 'betterbench'
  'runtime/python/Lib/site-packages/numpy-' = 'betterbench'
  'runtime/python/' = 'python'
  'tools/upi/' = 'upi'
  'tools/goose/' = 'goose'
}
$UpdFfmpegDll = '^bin/(avcodec|avformat|avutil|swresample|swscale)-[0-9]+\.dll\z'
$UpdRetiredPath = '^(?:share/radiance-(?:gguf|q4g)/|tools/gguf-coder/|share/doc/radiance/third_party/gguf-on-radiance\.|docs/gguf-coder\.md$|profiles/flashnext-coder-gguf-1card\.yaml$)|(?:^|/)(?:qwen4exp_gguf|ggufimport|q4g_(?:kernels|ref|stub))\.dll$'
$UpdFullOnlyIds = @('desktop', 'upi', 'goose', 'betterbench')
$UpdInstallState = @('.update-tmp', '.update.lock', 'current', 'current.new', 'current.old', 'update-state.json', 'user', 'versions')
$UpdManager = 'engine/manage.py'
$UpdManagedEntries = @('engine/manage.py', 'engine/hfget.py', 'engine/serve.py', 'engine/update.py', 'engine/forward.ps1', 'bin/brl-stacks.exe')
$UpdProductDesktop = '^(?:dashboard/|tools/(?:upi/|goose/|dashboard\.ps1$)|Brilliance Desktop\.exe$|bin/(?:BrillianceDashboard\.exe|WebView2Loader\.dll)$|share/doc/radiance/third_party/WebView2\.|docs/(?:DASHBOARD|DEEPSEEK-COMPUTER-USE)\.md$)'
$UpdProductDiagnostics = '^(?:tools/(?:validate|STACKS\.md$)|bin/(?:(?:radiance|brl_(?:engine|service|diagnostics))\.map|tekken-to-hf\.cmd|device_test\.exe|r4d_selftest\.exe|rad-(?:info|convert|export|sidecar|drafter|kbench|schemas|tokcheck|yaml)(?:\.[^/]*)?)$|libexec/brilliance/(?:resolve-stacks|tekken_to_hf)\.py$|share/radiance/(?:quantizers|recipes|fixtures)/|runtime/python/Lib/site-packages/(?:betterbench|numpy)(?:[./-]|$)|share/doc/radiance/third_party/(?:betterbench|numpy)\.|docs/VALIDATE-(?:RDNA4|GFX1200)\.md$)|\.rkb$|(?:^|/)libquant\.dll$'
$UpdFullOnlyPath = '^(?:dashboard/|tools/(?:upi/|goose/|dashboard\.ps1$|validate)|Brilliance Desktop\.exe$|bin/(?:BrillianceDashboard\.exe|WebView2Loader\.dll|tekken-to-hf\.cmd|device_test\.exe|r4d_selftest\.exe|rad-(?:convert|export|sidecar|drafter|kbench|schemas|tokcheck|yaml)(?:\.[^/]*)?)$|libexec/brilliance/tekken_to_hf\.py$|share/radiance/(?:quantizers|recipes|fixtures)/|runtime/python/Lib/site-packages/(?:betterbench|numpy)(?:[./-]|$)|share/doc/radiance/third_party/(?:WebView2|betterbench|numpy)\.|docs/(?:DASHBOARD|DEEPSEEK-COMPUTER-USE)\.md$)|\.rkb$|(?:^|/)libquant\.dll$'
$UpdProviderFiles = @{
  'engine' = @('share/radiance/architectures/ernie55.dll', 'share/radiance/architectures/qwen4exp_fp8.dll', 'share/radiance/architectures/relicy2k.dll', 'share/radiance/kernels/glm.dll', 'share/radiance/kernels/libavx.dll', 'share/radiance/kernels/libref.dll', 'share/radiance/kernels/spechub.dll', 'share/radiance/quantizers/libquant.dll')
  'ktq' = @('share/doc/radiance/third_party/radiance-ktq-exllamav3.LICENSE', 'share/doc/radiance/third_party/radiance-ktq-ggml.LICENSE', 'share/doc/radiance/third_party/radiance-ktq.LICENSE', 'share/doc/radiance/third_party/radiance-ktq.NOTICE', 'share/radiance-ktq/architectures/bailing_ktq.dll', 'share/radiance-ktq/architectures/gemma4_ktq.dll', 'share/radiance-ktq/architectures/hyv4flash_ktq.dll', 'share/radiance-ktq/architectures/museglimmer_ktq.dll', 'share/radiance-ktq/architectures/nemochonk_ktq.dll', 'share/radiance-ktq/architectures/nemotron35_embed_ktq.dll', 'share/radiance-ktq/architectures/qwen4_ktq.dll')
  'nemochonk' = @('share/radiance/architectures/mistrallarge5.dll')
  'nemosand' = @('share/doc/radiance/third_party/NemoSand.LICENSE', 'share/radiance/architectures/nemosand.dll')
  'nemotronnano' = @('share/radiance/architectures/nemotronnano.dll')
  'mesh' = @('share/radiance-mesh/architectures/mistrallarge5.dll')
  'tp4lab' = @('share/radiance-tp4lab/architectures/mistrallarge5.dll')
  'opencast' = @('share/radiance-opencast/kernels/opencast.dll', 'share/radiance-opencast/python/ocast_cli.py')
  'looper' = @('share/radiance-looper/architectures/qwen4exp_fp8.dll', 'share/radiance-looper/kernels/loopk.dll')
}
$UpdGpuFiles = @{
  'engine' = @('share/radiance/kernels/libgeneric.dll', 'share/radiance/kernels/libr4d.dll')
  'ktq' = @('share/radiance-ktq/kernels/ktqi.dll', 'share/radiance-ktq/kernels/libr4d_bailing.dll', 'share/radiance-ktq/kernels/libr4d_heph.dll', 'share/radiance-ktq/kernels/libr4d_hy4flash.dll', 'share/radiance-ktq/kernels/libr4d_museglimmer.dll', 'share/radiance-ktq/kernels/libr4d_nemochonk.dll')
  'nemochonk' = @('share/radiance/kernels/nano_r4d.dll')
  'nemosand' = @('share/radiance/kernels/sand_mem.dll')
  'pearcenator' = @('share/radiance/kernels/pearce_r4d.dll')
  'mesh' = @('share/radiance-mesh/kernels/libr4d_mesh.dll')
  'qwen4' = @('share/radiance-qwen4/kernels/libr4d_qwen4.dll')
  'ernie55' = @('share/radiance-ernie55/kernels/libr4d_ernie55.dll')
}
$UpdCompAbi = $UpdCompContracts.abi
# END generated component policy
# Schema 1 kept KTQ in the stock plugin directories.
function Get-UpdCombinedPath([string]$path) {
  return ($path -creplace '^share/radiance-ktq/', 'share/radiance/')
}
$UpdProviderOwners = [System.Collections.Generic.Dictionary[string,string]]::new([StringComparer]::Ordinal)
$UpdProviderDlls = @{}
foreach ($inventory in $UpdProviderFiles, $UpdGpuFiles) {
  foreach ($id in $inventory.Keys) {
    foreach ($path in $inventory[$id]) {
      $UpdProviderOwners.Add($path, $id)
      if ($path -cmatch '^share/radiance-ktq/') {
        $UpdProviderOwners.Add((Get-UpdCombinedPath $path), $id)
        $UpdProviderDlls[[IO.Path]::GetFileName($path)] = $path
      }
    }
  }
}

# ============================================================================== small helpers
function Get-UpdAttr([string]$p) {
  try { return [IO.File]::GetAttributes($p) } catch { return $null }
}
function Test-UpdLink([string]$p) { $a = Get-UpdAttr $p; return ($null -ne $a -and ($a -band $RP)) }
function Read-UpdJson([string]$p) {
  if (-not $p -or -not (Test-Path -LiteralPath $p -PathType Leaf)) { return $null }
  try { return (ConvertFrom-Json ([IO.File]::ReadAllText($p, [Text.Encoding]::UTF8))) } catch { return $null }
}
# Written whole or not at all: a temporary file beside it, then swapped in.
function Write-UpdText([string]$p, [string]$text, [string]$backup = '') {
  $tmp = "$p.tmp-$PID"
  [IO.File]::WriteAllText($tmp, $text, $Utf8)
  if (Test-Path -LiteralPath $p -PathType Leaf) {
    if ($backup -and -not (Test-Path -LiteralPath $backup)) {
      [IO.File]::Replace($tmp, $p, $backup)
    } else {
      [IO.File]::Replace($tmp, $p, [NullString]::Value)
    }
  } else { [IO.File]::Move($tmp, $p) }
}
function Write-UpdJson([string]$p, $obj) { Write-UpdText $p (($obj | ConvertTo-Json -Depth 6) + "`n") }
function Get-UpdSha([string]$p) { (Get-FileHash -Algorithm SHA256 -LiteralPath $p).Hash.ToLowerInvariant() }
function Get-UpdNow { [int64](([DateTime]::UtcNow - [DateTime]'1970-01-01').TotalSeconds) }

# A junction, made and removed as a link only. A junction is never removed with Remove-Item
# (Windows PowerShell 5.1 can delete what it points to): RemoveDirectory on the link itself.
function New-UpdJunction([string]$link, [string]$target) {
  New-Item -ItemType Junction -Path $link -Target $target | Out-Null
  if (-not (Test-UpdLink $link)) { throw "could not make the junction $link -> $target" }
}
function Remove-UpdLink([string]$p) {
  $a = Get-UpdAttr $p
  if ($null -eq $a) { return }
  if (-not ($a -band $RP)) { throw "internal: $p is not a link" }
  if ($a -band $DirA) { [IO.Directory]::Delete($p, $false) } else { [IO.File]::Delete($p) }
}
function Get-UpdLinkTarget([string]$p) {
  $t = @((Get-Item -LiteralPath $p -Force).Target) | Select-Object -First 1
  if (-not $t) { return $null }
  $t = "$t"
  if ($t.StartsWith('\??\')) { $t = $t.Substring(4) }
  if (-not [IO.Path]::IsPathRooted($t)) { $t = [IO.Path]::GetFullPath((Join-Path (Split-Path -Parent $p) $t)) }
  return $t.TrimEnd('\')
}
# A whole folder, deleted without ever entering a link: a link inside is removed as a link.
function Remove-UpdTree([string]$p) {
  $a = Get-UpdAttr $p
  if ($null -eq $a) { return }
  if ($a -band $RP) { Remove-UpdLink $p; return }
  if (-not ($a -band $DirA)) {
    if ($a -band [IO.FileAttributes]::ReadOnly) { [IO.File]::SetAttributes($p, ($a -band -bnot [IO.FileAttributes]::ReadOnly)) }
    [IO.File]::Delete($p); return
  }
  foreach ($e in [IO.Directory]::GetFileSystemEntries($p)) { Remove-UpdTree $e }
  [IO.Directory]::Delete($p, $false)
}
# The path with every junction or link in it replaced by what it points to (no compiled code: each
# component's attributes, and a link's target as PowerShell reads it).
function Resolve-UpdRealPath([string]$p) {
  try { $p = [IO.Path]::GetFullPath($p).TrimEnd('\') } catch { return $p }
  if ($p.StartsWith('\\')) { return $p }
  for ($round = 0; $round -lt 32; $round++) {
    $parts = $p.Split('\')
    $acc = $parts[0]
    $moved = $false
    for ($i = 1; $i -lt $parts.Count; $i++) {
      if ($parts[$i] -eq '') { continue }
      $acc = $acc + '\' + $parts[$i]
      $a = Get-UpdAttr $acc
      if ($null -eq $a) { return $p }
      if ($a -band $RP) {
        $t = $null
        try { $t = Get-UpdLinkTarget $acc } catch { }
        if (-not $t) { return $p }
        $rest = [string]::Join('\', $parts, $i + 1, $parts.Count - $i - 1)
        $p = $(if ($rest) { "$t\$rest" } else { $t })
        $moved = $true
        break
      }
    }
    if (-not $moved) { return $p }
  }
  return $p
}

# ============================================================================== component contract
# Relative paths in MANIFEST.json must stay under the package: no drive, UNC, leading slash, '..'
# segment, invalid filename character or Windows device name (Alternate Data Streams included).
function Test-UpdRelative([string]$rel) {
  if (-not ($rel -is [string]) -or -not $rel -or $rel.Contains([char]0)) { return $false }
  if ($rel.StartsWith('\') -or $rel.StartsWith('/') -or $rel -match '^[A-Za-z]:') { return $false }
  $badChars = [IO.Path]::GetInvalidFileNameChars()
  foreach ($part in ($rel -split '[\\/]')) {
    if (-not $part -or $part -eq '.' -or $part -eq '..') { return $false }
    if ($part.IndexOfAny($badChars) -ge 0) { return $false }
    if ($part -match '^(?i:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(\.|$)') { return $false }
  }
  return $true
}
function Test-UpdShaHex($value) { return ($value -is [string] -and $value -match '^[0-9a-f]{64}$') }
function Test-UpdIntEq($value, [int]$expected) {
  if ($null -eq $value -or $value -is [bool] -or $value -is [string]) { return $false }
  if (-not ($value -is [int] -or $value -is [long] -or $value -is [short] -or $value -is [byte] -or $value -is [decimal])) { return $false }
  return ([int64]$value -eq [int64]$expected)
}
function Get-UpdProp($obj, [string]$name) {
  if ($null -eq $obj) { return $null }
  $p = $obj.PSObject.Properties[$name]
  if ($null -eq $p) { return $null }
  $v = $p.Value
  # PowerShell unrolls a returned array into the pipeline: wrap single-element arrays
  # (e.g. a family component owning one path) so callers still see an array.
  if ($v -is [array]) { return ,$v }
  return $v
}
# Only an absent field denotes legacy Full. Do not coerce null, arrays or unknown names.
function Get-UpdEdition($man) {
  $field = $man.PSObject.Properties['edition']
  if ($null -eq $field) { return 'full' }
  if ($field.Name -ceq 'edition' -and $field.Value -is [string] -and
      $field.Value -cmatch '^(full|server)\z') { return $field.Value }
  return ''
}
function Get-UpdSuffix($man) {
  if ($man.variant) { return "-$($man.variant)" }
  $server = (Get-UpdEdition $man) -ceq 'server'
  if ("$($man.package)" -cmatch '-win64-(?:server-)?cpu\z') {
    if ($server) { return '-server-cpu' }
    return '-cpu'
  }
  if ($server) { return '-server' }
  return '-full'
}
function Test-UpdIdentity($man) {
  if ($man -isnot [pscustomobject]) { return 'MANIFEST.json is not an object' }
  if ($man.PSObject.Properties['handoff']) { return 'a handoff bootstrap is not a Brilliance installation' }
  $edition = Get-UpdEdition $man
  if (-not $edition) { return 'invalid MANIFEST.json edition (expected full or server)' }
  if ($edition -cne $UpdEdition) { return "wrong edition: package is $edition, this install is $UpdEdition" }
  if ($edition -ceq 'server' -and $man.PSObject.Properties['variant']) { return 'server edition forbids variant' }
  $variant = Get-UpdProp $man 'variant'
  if ($null -ne $variant -and ($variant -isnot [string] -or
      ($variant -and $variant -cnotmatch '^[a-z0-9]+(-[a-z0-9]+)*\z') -or $variant -in 'full', 'server', 'server-cpu')) {
    return 'invalid or reserved package variant'
  }
  if ("$variant" -cne $UpdVariant) {
    return "it is the $(if ($variant) { $variant } else { 'normal' }) package and this install is the $(if ($UpdVariant) { $UpdVariant } else { 'normal' }) one"
  }
  # Older installations and rollback copies may have a plain stem or no
  # package field. An explicit edition must name its matching payload.
  $package = Get-UpdProp $man 'package'
  $suffix = Get-UpdSuffix $man
  $legacy = -not $man.PSObject.Properties['edition'] -and -not $variant
  $validName = $package -is [string] -and $package.EndsWith("-win64$suffix", [StringComparison]::Ordinal)
  if ($legacy -and (-not $man.PSObject.Properties['package'] -or
      ($package -is [string] -and $package.EndsWith('-win64', [StringComparison]::Ordinal)))) { $validName = $true }
  if (-not $validName) { return 'package name disagrees with edition' }
  if ($suffix -cne $UpdSuffix) { return 'package CPU target disagrees with this install' }
}
function Test-UpdAbiEq($value) {
  if ($null -eq $value -or -not ($value -is [pscustomobject])) { return $false }
  $p = $value.PSObject.Properties
  if (@($p).Count -ne $UpdCompAbi.Count) { return $false }
  foreach ($k in $UpdCompAbi.Keys) {
    if ($k -cnotin @($p.Name)) { return $false }
    if (-not (Test-UpdIntEq $p[$k].Value $UpdCompAbi[$k])) { return $false }
  }
  return $true
}
function Test-UpdContractEq([string]$key, $value) {
  if ($key -cnotin $UpdCompContracts.Keys) { return $false }
  if ($key -ceq 'abi') { return (Test-UpdAbiEq $value) }
  return (Test-UpdIntEq $value $UpdCompContracts[$key])
}
# Case-sensitive lookup in manifest.files (PowerShell property lookup is case-insensitive).
function Get-UpdFileProp($fileProps, [string]$name) {
  $p = $fileProps[$name]
  if ($null -eq $p -or $p.Name -cne $name) { return $null }
  return $p
}
# Exclusive owner of a packaged path, matching classify() in win\engine\components.py.
function Test-UpdClassify([string]$path, [bool]$withProviders, [bool]$isolated) {
  if ($path -match $UpdRetiredPath) { return $null }
  # Reject stray copies even when rehashed and assigned to the catch-all engine component.
  $canonical = $UpdProviderDlls[$path.Substring($path.LastIndexOf('/') + 1)]
  if ($canonical) {
    if (-not $isolated) { $canonical = Get-UpdCombinedPath $canonical }
    if ($path -cne $canonical) { return $null }
  } elseif ($path -match '^share/radiance-ktq/') { return $null }
  if ($path -cin $UpdExact.Keys) { return $UpdExact[$path] }
  foreach ($prefix in $UpdPrefixes.Keys) {
    if ($path.StartsWith($prefix, [StringComparison]::Ordinal)) { return $UpdPrefixes[$prefix] }
  }
  if ($path -cmatch $UpdFfmpegDll) { return 'ffmpeg' }
  if ($UpdProviderOwners.ContainsKey($path) -and ($withProviders -or $UpdProviderOwners[$path] -ceq 'ktq')) {
    return $UpdProviderOwners[$path]
  }
  foreach ($family in $UpdCompFamilies) {
    if ($path.StartsWith("share/radiance-$family/")) { return $family }
  }
  return 'engine'
}
# Both providers and requires are exact, case-sensitive JSON string maps.
function Test-UpdStringMap($value, $expected) {
  if ($value -isnot [pscustomobject] -or @($value.PSObject.Properties).Count -ne $expected.Count) { return $false }
  foreach ($k in $expected.Keys) {
    $pr = $value.PSObject.Properties[$k]
    if (-not $pr -or $pr.Name -cne $k -or $pr.Value -isnot [string] -or $pr.Value -cne $expected[$k]) {
      return $false
    }
  }
  return $true
}
# Return only a frozen tuple, never the candidate's map.
function Get-UpdReviewedVersions($comp) {
  $field = $comp.PSObject.Properties['provider_versions']
  if ($field.Name -ceq 'provider_versions') {
    foreach ($versions in $UpdProviderVersions, $UpdPriorProviderVersions) {
      if (Test-UpdStringMap $field.Value $versions) { return $versions }
    }
  }
  return $null
}
function Get-UpdComponentVersion($man, [string]$cid, $versions) {
  $release = Get-UpdProp $man 'brilliance'
  if ($cid -ceq 'ktq') { return $versions.ktq }
  if ($UpdVersions.ContainsKey($cid)) { return $UpdVersions[$cid] }
  switch -CaseSensitive ($cid) {
    'engine' { return $release }
    'betterbench' {
      $v = Get-UpdProp $man.betterbench 'version'
      if ($v -is [string]) { return $v }
      return ''
    }
    'ffmpeg' {
      $archive = Get-UpdProp $man.ffmpeg 'archive'
      if ($archive -is [string] -and $archive -cmatch 'ffmpeg-(\d+\.\d+\.\d+)') { return $Matches[1] }
      return ''
    }
    'python' {
      $archives = Get-UpdProp $man.toolchain 'archives'
      foreach ($pr in $archives.PSObject.Properties) {
        if ($pr.Name -cmatch '^cpython-(\d+\.\d+\.\d+)\+') { return $Matches[1] }
      }
      return ''
    }
    default { return "$release-$cid" }
  }
}
# Exact dependency set required by each component (matches _requires in components.py).
function Get-UpdExpectedRequires($man, [string]$cid, $itemProps, [bool]$withProviders, $versions) {
  if ($cid -ceq 'engine') { return [ordered]@{} }
  $release = "$(Get-UpdProp $man 'brilliance')"
  $deps = [ordered]@{ engine = "==$release" }
  if ($cid -ceq 'betterbench' -and $itemProps['python']) {
    $py = Get-UpdComponentVersion $man 'python' $versions
    if (-not $withProviders -and -not $py) { $py = Get-UpdProp $itemProps['python'].Value 'version' }
    $deps['python'] = '==' + $py
  }
  if ($withProviders) {
    foreach ($dep in $UpdShared[$cid]) { $deps[$dep] = '==' + (Get-UpdComponentVersion $man $dep $versions) }
  }
  return $deps
}
# Rehashing a partial package must not make a missing plugin or notice acceptable.
function Test-UpdProviderPayload($man, $own, $seen, [bool]$isolated) {
  $package = Get-UpdProp $man 'package'
  $tc = Get-UpdProp $man 'toolchain'
  if (($man.PSObject.Properties['package'] -and $package -isnot [string]) -or
      ($man.PSObject.Properties['toolchain'] -and $tc -isnot [pscustomobject])) {
    return 'invalid package or toolchain'
  }
  $cpu = "$package".EndsWith('-cpu', [StringComparison]::Ordinal)
  $targets = Get-UpdProp $tc 'gpu_targets'
  if ($null -ne $targets -and ($targets -isnot [array] -or
      ($cpu -and $targets.Count) -or (-not $cpu -and
      ($targets.Count -ne $UpdTargets.Count -or @($UpdTargets | Where-Object { $_ -cnotin $targets }).Count)))) {
    'toolchain.gpu_targets disagrees with package variant'
  }
  foreach ($cid in ($UpdCompCore + $UpdFamilyIds)) {
    if (-not ($UpdProviderFiles.ContainsKey($cid) -or $UpdGpuFiles.ContainsKey($cid))) { continue }
    $want = @()
    if ($UpdProviderFiles.ContainsKey($cid)) { $want += $UpdProviderFiles[$cid] }
    if (-not $cpu -and $UpdGpuFiles.ContainsKey($cid)) { $want += $UpdGpuFiles[$cid] }
    foreach ($p in $want) {
      if ($UpdEdition -eq 'server' -and $p -match $UpdFullOnlyPath) { continue }
      if (-not $isolated) { $p = Get-UpdCombinedPath $p }
      if (-not $seen.ContainsKey($p) -or $seen[$p] -cne $cid) { "component $cid payload mismatch, missing $p" }
    }
    # The source package audit checks other stock engine files.
    if ($cid -ceq 'engine') {
      if ($cpu) {
        foreach ($p in $UpdGpuFiles.engine) {
          if ($seen.ContainsKey($p)) { "component engine payload mismatch, unexpected $p" }
        }
      }
    } elseif ($own[$cid].Paths.Count -ne $want.Count) {
      "component $cid payload mismatch, unexpected file count"
    }
  }
}
# Content hash: SHA256 over ordinal sorted UTF8 path + NUL + lower ASCII file hash + NUL.
function Get-UpdContentHash($fileProps, [string[]]$paths) {
  $sha = [Security.Cryptography.SHA256]::Create()
  $ms = New-Object IO.MemoryStream
  try {
    foreach ($p in $paths) {
      $fp = Get-UpdFileProp $fileProps $p
      if ($null -eq $fp) { return $null }
      $digest = "$($fp.Value)"
      if (-not (Test-UpdShaHex $digest)) { return $null }
      $b = $Utf8.GetBytes($p); $ms.Write($b, 0, $b.Length); $ms.WriteByte(0)
      $b = [Text.Encoding]::ASCII.GetBytes($digest); $ms.Write($b, 0, $b.Length); $ms.WriteByte(0)
    }
    return [BitConverter]::ToString($sha.ComputeHash($ms.ToArray())).Replace('-', '').ToLowerInvariant()
  } finally { $ms.Dispose(); $sha.Dispose() }
}
# Product receipts are managed engine files. Exclude them from the product hashes
# so that each receipt can describe its own product without a circular dependency.
function Get-UpdProductField($man) {
  if ($null -ne $man.components) { return $man.components.PSObject.Properties['products'] }
}
function Test-UpdProductKeys($obj, [string[]]$keys) {
  if ($obj -isnot [pscustomobject] -or @($obj.PSObject.Properties).Count -ne $keys.Count) { return $false }
  foreach ($key in $keys) {
    if (-not $key.Equals($obj.PSObject.Properties[$key].Name)) { return $false }
  }
  return $true
}
# Reproduce components.product_manifests' schema 1 JSON (sorted keys, two
# spaces, ASCII escapes and LF). ConvertTo-Json varies by PowerShell version.
# Paths have already passed the Windows name check and use forward slashes.
function Get-UpdProductReceipt([string]$id, [string]$version, [string]$content, [string[]]$paths) {
  $lines = @(
    '{'
    '  "content": "' + $content + '",'
    if ($id -cne 'updater') { '  "engine_api": ' + $UpdCompContracts.engine_api + ',' }
    '  "id": "' + $id + '",'
    '  "individual_updates": false,'
    '  "manifest": "components/' + $id + '/MANIFEST.json",'
    '  "paths": ['
    '    "' + ($paths -join ('",' + [char]10 + '    "')) + '"'
    '  ],'
    if ($id -ceq 'diagnostics') {
      '  "requires": {'
      '    "server": "==' + $version + '"'
      '  },'
    } else { '  "requires": {},' }
    '  "schema": 1,'
    '  "version": "' + $version + '"'
    '}'
    ''
  )
  return [regex]::Replace(($lines -join [char]10), '[^\x00-\x7e]', [Text.RegularExpressions.MatchEvaluator]{
    param($match)
    '\u' + ([int][char]$match.Value).ToString('x4')
  })
}
function Test-UpdProducts($products, $fileProps, [string]$release, [bool]$server) {
  if ($release -match '[\x00-\x1f"\\]') { return 'invalid product version' }
  $ids = @('server', 'updater')
  if (-not $server) { $ids += 'diagnostics', 'desktop' }
  if (-not (Test-UpdProductKeys $products $ids)) { return 'invalid components.products for this edition' }
  if (Get-UpdFileProp $fileProps $UpdManager) {
    foreach ($entryPoint in $UpdManagedEntries) {
      if (-not (Get-UpdFileProp $fileProps $entryPoint)) { return "missing Server product entry point: $entryPoint" }
    }
  }
  $paths = @{}
  $receipts = foreach ($id in $ids) {
    $paths[$id] = New-Object 'System.Collections.Generic.List[string]'
    "components/$id/MANIFEST.json"
  }
  foreach ($file in $fileProps) {
    $p = $file.Name
    if ($p -match '^components[\\/]') {
      if ($p -cnotin $receipts) { return "unexpected product receipt path: $p" }
      continue
    }
    $first = $p.Split('/')[0].TrimEnd(' ', '.')
    if ($first -in $UpdInstallState -or $first -in 'manifest.json', 'components') {
      return "reserved product manifest path: $p"
    }
    $id = 'server'
    if ($p -cin $UpdCompEssential.updater) { $id = 'updater' }
    elseif ($p -match $UpdProductDesktop) { $id = 'desktop' }
    elseif ($p -match $UpdProductDiagnostics) { $id = 'diagnostics' }
    if (-not $paths.ContainsKey($id)) { return "server edition forbids $id product file: $p" }
    $paths[$id].Add($p)
  }
  $keys = 'version', 'requires', 'content', 'manifest', 'individual_updates'
  foreach ($id in $ids) {
    $product = $products.$id
    if (-not $paths[$id].Count) { return "empty product: $id" }
    if (-not (Test-UpdProductKeys $product $keys)) { return "invalid product $id fields" }
    if ($product.version -isnot [string] -or -not $release.Equals($product.version)) {
      return "product $id version disagrees with manifest.brilliance"
    }
    if ($product.individual_updates -isnot [bool] -or $product.individual_updates) {
      return "product $id individual_updates must be disabled (false)"
    }
    $requires = @{}
    if ($id -ceq 'diagnostics') { $requires.server = "==$release" }
    if (-not (Test-UpdStringMap $product.requires $requires)) { return "product $id has invalid requires" }
    $receipt = "components/$id/MANIFEST.json"
    $entry = Get-UpdFileProp $fileProps $receipt
    if ($product.manifest -isnot [string] -or -not $receipt.Equals($product.manifest) -or
        -not $entry) { return "invalid or missing product receipt: $receipt" }
    $paths[$id].Sort([StringComparer]::Ordinal)
    $want = Get-UpdContentHash $fileProps ($paths[$id].ToArray())
    if ($product.content -isnot [string] -or -not $product.content.Equals($want)) {
      return "product $id content hash disagrees with manifest.files"
    }
    $text = Get-UpdProductReceipt $id $release $want ($paths[$id].ToArray())
    $sha = [Security.Cryptography.SHA256]::Create()
    try {
      $digest = [BitConverter]::ToString($sha.ComputeHash($Utf8.GetBytes($text))).Replace('-', '').ToLowerInvariant()
    } finally { $sha.Dispose() }
    if ($entry.Value -cne $digest) { return "stale product receipt: $receipt" }
  }
}
$UpdRankModules = @('service','diagnostics') |
  ForEach-Object { "bin/brl_$_.dll" }
$UpdPrivateFile = '(^|[\\/])(?:brl_[^\\/]*\.(?:dll|map)|radiance\.map)\z'
function Test-UpdDistinctBinaries($files, [string[]]$binaries) {
  $digests = @{}
  foreach ($rel in $binaries) {
    $digest = $files.$rel
    if (-not (Test-UpdShaHex $digest) -or $digest.Length -ne 64 -or $digests.ContainsKey($digest)) { return $false }
    $digests[$digest] = $true
  }
  return $true
}
function Test-UpdRuntime($man) {
  # Filter a collection even for a single-file legacy manifest. Scalar
  # -like returns a Boolean, and @($false).Count is one.
  $names = @($man.files.PSObject.Properties.Name)
  $runtime = @($names -match '^runtime[\\/]brt[\\/]')
  $engine = 'bin/brl_engine.dll'
  $cpu = $UpdSuffix -like '*-cpu'
  $privateFiles = @($names -match $UpdPrivateFile)
  # Input provenance distinguishes current packages even if every private
  # DLL is missing. Historical schemas 2 and 3 remain rollback targets.
  $dlls = @()
  $schema = 2
  $legacy = @('bin/radiance.map', $engine, 'bin/brl_engine.map')
  if ($man.PSObject.Properties['verified_inputs'] -or $man.PSObject.Properties['developer_inputs'] -or
      ($cpu -and $privateFiles -ccontains $engine) -or @($privateFiles | Where-Object { $_ -cnotin $legacy }).Count) {
    $dlls = @($engine) + $UpdRankModules
    $schema = 4
  } elseif ($privateFiles -ccontains $engine) {
    $dlls += $engine
    $schema = 3
  }
  $allowed = $dlls
  if ($UpdEdition -ceq 'full') {
    $allowed += 'bin/radiance.map'
    $allowed += @($dlls -replace '\.dll\z', '.map')
  }
  foreach ($rel in $privateFiles) {
    if ($rel -cnotin $allowed) { return 'invalid Brilliance Runtime identity' }
  }
  if ($schema -eq 4 -and $privateFiles.Count -ne $allowed.Count) { return 'invalid Brilliance Runtime identity' }
  if ($cpu) {
    if ($runtime.Count -or $man.PSObject.Properties['brilliance_runtime'] -or
        ($dlls.Count -and -not (Test-UpdDistinctBinaries $man.files (@('bin/radiance.exe') + $dlls)))) {
      return 'invalid Brilliance Runtime identity'
    }
    return
  }
  $gpu = $man.PSObject.Properties['edition'] -and $UpdSuffix -in '-full', '-server'
  if (-not $gpu -and -not $runtime.Count -and -not $man.PSObject.Properties['brilliance_runtime'] -and -not $dlls.Count) { return }
  $rt = $man.brilliance_runtime
  $keys = 'schema', 'mode', 'device', 'supervisor', 'rank', 'source_commit'
  if ($schema -ge 3) { $keys += 'engine' }
  if ($schema -eq 4) { $keys += 'modules' }
  if ($man.PSObject.Properties['brilliance_runtime'].Name -cne 'brilliance_runtime' -or
      -not (Test-UpdProductKeys $rt $keys) -or $rt.schema -is [decimal] -or
      -not (Test-UpdIntEq $rt.schema $schema) -or
      ($dlls.Count -and ($rt.engine -isnot [string] -or -not $engine.Equals($rt.engine))) -or
      -not 'integrated'.Equals($rt.mode) -or -not 'brt-hip'.Equals($rt.device) -or
      -not 'runtime/brt/radiance.exe'.Equals($rt.supervisor) -or -not 'bin/radiance.exe'.Equals($rt.rank) -or
      $man.source_commit -isnot [string] -or -not $man.source_commit -or
      -not $man.source_commit.Equals($rt.source_commit)) {
    return 'invalid Brilliance Runtime identity'
  }
  if ($schema -eq 4) {
    if ($rt.modules -isnot [array] -or $rt.modules.Count -ne $UpdRankModules.Count) {
      return 'invalid Brilliance Runtime identity'
    }
    for ($i = 0; $i -lt $UpdRankModules.Count; $i++) {
      if ($rt.modules[$i] -isnot [string] -or -not $UpdRankModules[$i].Equals($rt.modules[$i])) {
        return 'invalid Brilliance Runtime identity'
      }
    }
  }
  $binaries = @($rt.supervisor, $rt.rank) + $dlls
  $required = $binaries + 'libexec/brilliance/native-local.yaml'
  if ($man.PSObject.Properties['edition']) { $required += 'engine/model_plugins.py' }
  if ($UpdEdition -eq 'full') { $required += 'dashboard/model_plugins.py' }
  foreach ($rel in $required) {
    if (-not $man.files.$rel) { return "$rel is not in MANIFEST.json" }
  }
  if (-not (Test-UpdDistinctBinaries $man.files $binaries)) { return 'invalid Brilliance Runtime identity' }
  $expected = @{'runtime/brt/radiance.exe' = $true}
  foreach ($name in @($names -like 'bin/*.dll')) {
    if ($name -in $dlls) { continue }
    $dll = $name.Substring(4)
    if ($dll -in 'WebView2Loader.dll','amdhip64_7.dll','amd_comgr.dll','rocm_kpack.dll') { continue }
    $expected["runtime/brt/$dll"] = $true
    if ($man.files."runtime/brt/$dll" -ne $man.files.$name) { return "runtime dependency mismatch for $dll" }
  }
  foreach ($rel in $runtime) {
    if (-not $expected.ContainsKey($rel)) { return "unexpected runtime file: $rel" }
  }
}
function Test-UpdRuntimeTree([string]$dir, $man) {
  # Rollback tolerates user files, but never unmanaged private DLLs beside the rank.
  if (-not (Test-UpdSafePath $dir 'bin' -AllowMissing)) { return 'unsafe or linked managed path: bin' }
  $bin = Join-Path $dir 'bin'
  if ([IO.Directory]::Exists($bin)) {
    foreach ($path in [IO.Directory]::GetFileSystemEntries($bin)) {
      $rel = 'bin/' + [IO.Path]::GetFileName($path)
      if ($rel -notmatch $UpdPrivateFile) { continue }
      if (-not (Test-UpdSafePath $dir $rel)) { return "unsafe or linked managed path: $rel" }
      if (-not $rel.Equals($man.files.PSObject.Properties[$rel].Name)) { return "$rel is not in MANIFEST.json" }
    }
  }
  if (-not (Test-UpdSafePath $dir 'runtime/brt' -AllowMissing)) { return 'unsafe or linked runtime/brt' }
  $privateDir = Join-Path $dir 'runtime\brt'
  if (-not (Test-Path -LiteralPath $privateDir)) { return }
  if (-not $man.brilliance_runtime -or -not (Test-Path -LiteralPath $privateDir -PathType Container)) {
    return 'invalid Brilliance Runtime identity'
  }
  foreach ($file in (Get-UpdFiles $privateDir -Links)) {
    $rel = 'runtime/brt/' + $file.Replace('\', '/')
    if (-not $man.files.PSObject.Properties[$rel]) { return "$rel is not in MANIFEST.json" }
  }
}
# Port of win\engine\components.py validate_manifest, with extra safe-path checks. A manifest
# without a components block is legacy and accepted; any declared contract must match exactly.
function Test-UpdComponents($man) {
  $bad = New-Object System.Collections.Generic.List[string]
  if ($null -eq $man -or -not ($man -is [pscustomobject])) { $bad.Add('MANIFEST.json is not an object'); return $bad }
  $identity = Test-UpdIdentity $man
  if ($identity) { $bad.Add($identity); return $bad }
  $runtimeProblem = Test-UpdRuntime $man
  if ($runtimeProblem) { $bad.Add($runtimeProblem) }
  $server = $UpdEdition -ceq 'server'
  $upi = $man.PSObject.Properties['upi']
  $core = $UpdCompCore
  if ($server) {
    if (-not (Test-UpdIntEq (Get-UpdProp $man.components 'schema') 2)) {
      $bad.Add('server edition requires components schema 2'); return $bad
    }
    foreach ($key in @($UpdFullOnlyIds + 'goose_scheduler')) {
      if ($man.PSObject.Properties[$key]) { $bad.Add("server edition forbids $key provenance") }
    }
  } elseif ($null -ne $upi) {
    if ($man.files -isnot [pscustomobject]) { $bad.Add('manifest.files must be an object'); return $bad }
    if (-not (Get-UpdFileProp $man.files.PSObject.Properties $UpdVerifiedModels)) {
      $bad.Add("missing $UpdVerifiedModels")
    }
    $exe = Get-UpdFileProp $man.files.PSObject.Properties $UpdUpiExe
    if ($upi.Name -cne 'upi' -or -not $exe -or
        -not (Test-UpdStringMap $upi.Value @{ version = $UpdVersions.upi; sha256 = $exe.Value })) {
      $bad.Add('invalid upi provenance')
    }
    if ($man.PSObject.Properties['goose'] -or $man.PSObject.Properties['goose_scheduler'] -or
        @($man.files.PSObject.Properties.Name -match $UpdGoosePath).Count) {
      $bad.Add('unexpected Goose payload or provenance in upi package')
    }
  } else {
    # Both schema 1 and earlier schema 2 Full packages shipped Goose.
    $core = $UpdGooseCore
    foreach ($file in $man.files.PSObject.Properties) {
      if ($file.Name -match '^tools[\\/]upi[\\/]') { $bad.Add('missing upi provenance'); break }
    }
  }
  $productField = Get-UpdProductField $man
  if ($null -eq $productField) {
    foreach ($file in $man.files.PSObject.Properties) {
      if ($file.Name -match '^components[\\/]') { $bad.Add('product receipt paths require components.products'); break }
    }
  }
  if ($null -eq $man.PSObject.Properties['components']) {
    foreach ($file in $man.files.PSObject.Properties) {
      if (-not $bad.Count -and $file.Name -match '^share[\\/]radiance-ktq[\\/]') {
        $bad.Add('isolated provider homes require a components contract')
        break
      }
    }
    if ($upi -and -not $bad.Count) { $bad.Add('upi requires a schema 2 component contract') }
    return $bad
  }
  $release = Get-UpdProp $man 'brilliance'
  if (-not ($release -is [string]) -or -not $release) {
    $bad.Add('manifest.brilliance must be a non-empty string'); return $bad
  }
  $files = Get-UpdProp $man 'files'
  if ($null -eq $files -or -not ($files -is [pscustomobject])) { $bad.Add('manifest.files must be an object'); return $bad }
  $fileProps = $files.PSObject.Properties
  if ($server) {
    foreach ($path in 'Brilliance Server.cmd', 'tools/support-report.ps1', 'libexec/brilliance/support-v1.json') {
      if (-not (Get-UpdFileProp $fileProps $path)) { $bad.Add("server edition lacks $path") }
    }
  }
  $seenCase = @{}
  foreach ($pr in $fileProps) {
    if ($server -and $pr.Name -match $UpdFullOnlyPath) { $bad.Add("server edition forbids $($pr.Name)") }
    if ($pr.Name.Contains('\') -or -not (Test-UpdRelative $pr.Name)) { $bad.Add("unsafe manifest path '$($pr.Name)'") }
    elseif ($pr.Value -isnot [string] -or $pr.Value -cnotmatch '^[0-9a-f]{64}\z') { $bad.Add("invalid SHA256 for $($pr.Name)") }
    $folded = $pr.Name.ToLowerInvariant()
    if ($seenCase.ContainsKey($folded)) {
      $bad.Add("duplicate path (case-insensitive): $($seenCase[$folded]) and $($pr.Name)")
    } else { $seenCase[$folded] = $pr.Name }
    if ($bad.Count -ge 8) { $bad.Add('...'); return $bad }
  }
  $comp = Get-UpdProp $man 'components'
  if ($null -eq $comp -or -not ($comp -is [pscustomobject])) { $bad.Add('components must be an object'); return $bad }
  $schema = Get-UpdProp $comp 'schema'
  $isolated = Test-UpdIntEq $schema 2
  if (-not $isolated -and -not (Test-UpdIntEq $schema 1)) { $bad.Add('unsupported components schema'); return $bad }
  if ($upi -and -not $isolated) { $bad.Add('upi requires a schema 2 component contract') }
  if ($null -ne $productField) {
    if (-not $isolated) { $bad.Add('components.products requires schema 2') }
    elseif (-not $productField.Name.Equals('products')) { $bad.Add('invalid components.products key') }
    elseif (-not $bad.Count) {
      $problem = Test-UpdProducts $productField.Value $fileProps $release $server
      if ($problem) { $bad.Add($problem) }
    }
  }
  $indiv = Get-UpdProp $comp 'individual_updates'
  if (-not ($indiv -is [bool]) -or $indiv) { $bad.Add('individual_updates must be disabled (false)') }
  # Only schema 1 can omit the provider map. Null or malformed maps always fail.
  $withProviders = $isolated -or $null -ne $comp.PSObject.Properties['providers']
  $versions = $UpdPriorProviderVersions  # Schema 1 had no provider_versions.
  if ($isolated) {
    $pin = Get-UpdProp $man 'upstream'
    if ($pin -isnot [string] -or $pin -cne $UpdRadiancePin) { $bad.Add('unsupported Radiance upstream pin') }
    $versions = Get-UpdReviewedVersions $comp
    if (-not $versions) { $bad.Add('unsupported provider versions'); return $bad }
  }
  $allowed = $UpdLegacyIds
  if ($withProviders) {
    $allowed = $core + $UpdFamilyIds
    if ($comp.PSObject.Properties['providers'].Name -cne 'providers' -or
        -not (Test-UpdStringMap (Get-UpdProp $comp 'providers') $UpdProviders)) {
      $bad.Add('invalid components.providers mapping')
    }
  }
  foreach ($k in @('engine_api', 'catalog_schema', 'abi')) {
    if (-not (Test-UpdContractEq $k (Get-UpdProp $comp $k))) { $bad.Add("unsupported $k contract") }
  }
  $items = Get-UpdProp $comp 'items'
  if ($null -eq $items -or -not ($items -is [pscustomobject]) -or -not @($items.PSObject.Properties).Count) {
    $bad.Add('components.items must be a non-empty object'); return $bad
  }
  $itemProps = $items.PSObject.Properties
  $own = @{}
  foreach ($ip in $itemProps) {
    $cid = $ip.Name; $item = $ip.Value
    if ($server -and $cid -in $UpdFullOnlyIds) { $bad.Add("server edition forbids component $cid"); continue }
    if ($cid -cnotin $allowed) { $bad.Add("unknown component '$cid'"); continue }
    if ($null -eq $item -or -not ($item -is [pscustomobject])) { $bad.Add("component ${cid} must be an object"); continue }
    if ($item.PSObject.Properties['files'] -or $item.PSObject.Properties['hashes']) {
      $bad.Add("component ${cid} must not duplicate file hashes")
    }
    $version = Get-UpdProp $item 'version'
    if (-not ($version -is [string]) -or -not $version) { $bad.Add("component ${cid} has no version") }
    elseif ($withProviders -and $version -cne (Get-UpdComponentVersion $man $cid $versions)) {
      $bad.Add("component $cid version disagrees with package pin")
    }
    $requires = Get-UpdProp $item 'requires'
    $reqEmpty = ($null -eq $requires -or -not ($requires -is [pscustomobject]) -or -not @($requires.PSObject.Properties).Count)
    if ($reqEmpty -ne ($cid -ceq 'engine')) { $bad.Add("component ${cid} has invalid requires") }
    $compatibility = Get-UpdProp $item 'compatibility'
    if ($null -eq $compatibility -or -not ($compatibility -is [pscustomobject])) {
      $bad.Add("component ${cid} compatibility must be an object")
    } else {
      if ($withProviders -and @($compatibility.PSObject.Properties).Count -ne $UpdCompCompat[$cid].Count) {
        $bad.Add("component $cid has unexpected compatibility fields")
      }
      foreach ($cp in $compatibility.PSObject.Properties) {
        if (-not (Test-UpdContractEq $cp.Name $cp.Value)) {
          $bad.Add("component ${cid} incompatible contract $($cp.Name)")
        }
      }
      foreach ($k in $UpdCompCompat[$cid]) {
        if (-not (Test-UpdContractEq $k (Get-UpdProp $compatibility $k))) {
          $bad.Add("component ${cid} missing contract $k")
        }
      }
    }
    $paths = Get-UpdProp $item 'paths'
    if (-not ($paths -is [array]) -or -not @($paths).Count) {
      $bad.Add("component ${cid} paths must be a sorted unique list"); continue
    }
    $arr = @($paths)
    $badPaths = $false
    foreach ($p in $arr) { if (-not ($p -is [string])) { $badPaths = $true } }
    $sorted = @($arr.Clone())
    [Array]::Sort($sorted, [StringComparer]::Ordinal)
    $ordered = ($arr.Count -eq $sorted.Count)
    for ($i = 0; $ordered -and $i -lt $arr.Count; $i++) { if ($arr[$i] -cne $sorted[$i]) { $ordered = $false } }
    if ($badPaths -or -not $ordered) { $bad.Add("component ${cid} paths must be a sorted unique list"); continue }
    foreach ($p in $arr) { if (-not (Test-UpdRelative $p)) { $bad.Add("unsafe path '$p' in component ${cid}") } }
    $content = Get-UpdProp $item 'content'
    if (-not (Test-UpdShaHex $content)) { $bad.Add("component ${cid} content hash is invalid"); continue }
    $own[$cid] = [pscustomobject]@{ Content = $content; Paths = $arr }
  }
  $seen = [System.Collections.Generic.Dictionary[string,string]]::new([StringComparer]::Ordinal)
  foreach ($cid in $own.Keys) {
    $entry = $own[$cid]
    $paths = [string[]]@($entry.Paths)
    $want = Get-UpdContentHash $fileProps $paths
    if ($null -eq $want) { $bad.Add("component ${cid} owns files missing from manifest.files") }
    elseif ($entry.Content -cne $want) { $bad.Add("component ${cid} content hash disagrees with manifest.files") }
    foreach ($p in $paths) {
      if ($null -eq (Get-UpdFileProp $fileProps $p)) { $bad.Add("component ${cid} owns missing file '$p'") }
      elseif ($seen.ContainsKey($p)) { $bad.Add("duplicate ownership of '$p': $($seen[$p]) and ${cid}") }
      else { $seen[$p] = $cid }
    }
  }
  foreach ($ip in $itemProps) {
    $cid = $ip.Name
    if (-not $own.ContainsKey($cid)) { continue }
    foreach ($p in [string[]]@($own[$cid].Paths)) {
      if ($seen.ContainsKey($p) -and $seen[$p] -ceq $cid) {
        $owner = Test-UpdClassify $p $withProviders $isolated
        if ($null -eq $owner) { $bad.Add("invalid provider path for schema ${schema}: $p") }
        elseif ($owner -cne $cid) { $bad.Add("component ${cid} owns path owned by ${owner}: $p") }
      }
    }
  }
  $unowned = @($fileProps | Where-Object { -not $seen.ContainsKey([string]$_.Name) })
  if ($unowned.Count) { $bad.Add("unowned manifest files: $($unowned[0].Name) (+$($unowned.Count - 1))") }
  foreach ($cid in $core) {
    if ($server -and $cid -in $UpdFullOnlyIds) { continue }
    if (-not $itemProps[$cid]) { $bad.Add("missing required component $cid"); continue }
    foreach ($p in $UpdCompEssential[$cid]) {
      if (-not $isolated) { $p = Get-UpdCombinedPath $p }
      if (-not ($seen.ContainsKey($p) -and $seen[$p] -ceq $cid)) {
        $bad.Add("component ${cid} lacks essential files: $p")
      }
    }
  }
  if (-not $itemProps['engine']) {
    $bad.Add('engine version disagrees with manifest.brilliance')
  } elseif ("$(Get-UpdProp $itemProps['engine'].Value 'version')" -cne $release) {
    $bad.Add('engine version disagrees with manifest.brilliance')
  }
  if ($withProviders) {
    foreach ($problem in @(Test-UpdProviderPayload $man $own $seen $isolated)) { $bad.Add($problem) }
  }
  foreach ($ip in $itemProps) {
    $cid = $ip.Name; $item = $ip.Value
    $requires = Get-UpdProp $item 'requires'
    $expected = Get-UpdExpectedRequires $man $cid $itemProps $withProviders $versions
    if (-not (Test-UpdStringMap $requires $expected)) {
      $bad.Add("component ${cid} has invalid required dependencies"); continue
    }
    foreach ($rp in $requires.PSObject.Properties) {
      $dep = $rp.Name; $constraint = "$($rp.Value)"
      if (-not $itemProps[$dep]) { $bad.Add("component ${cid} requires absent '$dep'"); continue }
      if (-not ($constraint -is [string]) -or -not $constraint.StartsWith('==')) {
        $bad.Add("component ${cid} has unsupported version constraint for '$dep'"); continue
      }
      $depVer = "$(Get-UpdProp $itemProps[$dep].Value 'version')"
      if ($depVer -cne $constraint.Substring(2)) {
        $bad.Add("component ${cid} requires $dep $($constraint.Substring(2)), found $depVer")
      }
    }
  }
  if ($bad.Count -gt 8) { $bad.Add('...') }
  return $bad
}

# ============================================================================== links and safe paths
# Hard links are not ReparsePoints: check nNumberOfLinks through a tiny Win32 probe (no external
# process, no Python, no persisted assembly). Failed probes fail closed.
function Get-UpdHardLinkCount([string]$p) {
  if (-not ('BrillianceUpdLinkProbe' -as [type])) {
    $src = @'
using System;
using System.Runtime.InteropServices;
public static class BrillianceUpdLinkProbe {
  [StructLayout(LayoutKind.Sequential)]
  public struct Info {
    public uint Attr;
    public uint C0, C1, A0, A1, W0, W1;
    public uint Volume, SizeHigh, SizeLow, Links, IndexHigh, IndexLow;
  }
  [DllImport("kernel32.dll", SetLastError = true)]
  public static extern bool GetFileInformationByHandle(IntPtr handle, out Info info);
}
'@
    Add-Type -TypeDefinition $src -ErrorAction Stop
  }
  $fs = [IO.File]::Open($p, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
  try {
    $info = New-Object BrillianceUpdLinkProbe+Info
    if (-not [BrillianceUpdLinkProbe]::GetFileInformationByHandle($fs.SafeFileHandle.DangerousGetHandle(), [ref]$info)) {
      throw "cannot read the link count of $p"
    }
    return [int]$info.Links
  } finally { $fs.Dispose() }
}
# True when $rel stays under $base and no existing component (including ancestors) is a link,
# junction, symlink or hard link. Missing targets are allowed with -AllowMissing.
function Test-UpdSafePath([string]$base, [string]$rel, [switch]$AllowMissing) {
  if (-not (Test-UpdRelative $rel)) { return $false }
  $b = [IO.Path]::GetFullPath($base).TrimEnd('\')
  $ancestor = $b
  while ($ancestor.Length -gt 3) {
    $a = Get-UpdAttr $ancestor
    if ($null -ne $a -and ($a -band $RP)) { return $false }
    $parent = Split-Path -Parent $ancestor
    if ($parent -eq $ancestor) { break }
    $ancestor = $parent
  }
  $parts = $rel.Replace('/', '\').Split('\')
  $acc = $b
  for ($i = 0; $i -lt $parts.Count; $i++) {
    $acc = Join-Path $acc $parts[$i]
    $a = Get-UpdAttr $acc
    if ($null -eq $a) { return [bool]$AllowMissing }
    if ($a -band $RP) { return $false }
    if ($i -eq $parts.Count - 1 -and -not ($a -band $DirA)) {
      try { if ((Get-UpdHardLinkCount $acc) -gt 1) { return $false } } catch { return $false }
    }
  }
  return $true
}

# ============================================================================== versions
# The manual r2 build follows the same-day hotfix. Keep its displayed version
# while ignoring that older stable package for notices, checks and installs.
function Get-UpdInstalledVersion([string]$s) {
  $v = ConvertTo-UpdVersion $s
  if ($v -and $v.Text -ceq '2026.12.18-r2') { $v.Pre = '' }
  return $v
}

function ConvertTo-UpdVersion([string]$s) {
  if (-not $s) { return $null }
  $s = $s.Trim()
  if ($s.StartsWith('v')) { $s = $s.Substring(1) }
  if ($s -notmatch '^(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?$') { return $null }
  return [pscustomobject]@{ Text = $s; N = @([int]$Matches[1], [int]$Matches[2], [int]$Matches[3]); Pre = "$($Matches[4])" }
}
# -1, 0 or 1, as semantic versions order: a pre-release sorts before its release. Releases after 0.4.6
# are named by their ship date (2026.12.13), three numbers like the rest, so every date version sorts
# above 0.4.6 and every 0.x. win\tools\brl_version.py is the same rule for the release tools, and
# brl_version_test.py checks that the two agree.
function Compare-UpdVersion($a, $b) {
  for ($i = 0; $i -lt 3; $i++) { if ($a.N[$i] -ne $b.N[$i]) { return $(if ($a.N[$i] -lt $b.N[$i]) { -1 } else { 1 }) } }
  if ($a.Pre -eq $b.Pre) { return 0 }
  if (-not $a.Pre) { return 1 }
  if (-not $b.Pre) { return -1 }
  $x = $a.Pre.Split('.'); $y = $b.Pre.Split('.')
  for ($i = 0; $i -lt [Math]::Min($x.Count, $y.Count); $i++) {
    $xn = 0; $yn = 0
    $xi = [int]::TryParse($x[$i], [ref]$xn); $yi = [int]::TryParse($y[$i], [ref]$yn)
    if ($xi -and $yi) { if ($xn -ne $yn) { return $(if ($xn -lt $yn) { -1 } else { 1 }) }; continue }
    if ($xi) { return -1 }
    if ($yi) { return 1 }
    $c = [string]::CompareOrdinal($x[$i], $y[$i])
    if ($c -ne 0) { return $(if ($c -lt 0) { -1 } else { 1 }) }
  }
  return $(if ($x.Count -lt $y.Count) { -1 } elseif ($x.Count -gt $y.Count) { 1 } else { 0 })
}

# ============================================================================== where this runs
# Kind: versioned (R\versions\<v>, run through R\current or directly), flat (an unzipped package),
# scoop (Scoop's apps\<app>\<version>\Brilliance), source (a checkout: no MANIFEST.json).
function Get-UpdLayout([string]$pkg) {
  $pkg = [IO.Path]::GetFullPath($pkg).TrimEnd('\')
  $leaf = Split-Path -Leaf $pkg
  $parent = Split-Path -Parent $pkg
  $man = Read-UpdJson (Join-Path $pkg 'MANIFEST.json')
  $ver = $(if ($man) { "$($man.brilliance)" } else { '' })
  $kind = 'flat'; $root = $pkg
  if (($leaf -eq 'current' -or $leaf -eq 'current.old') -and (Test-Path -LiteralPath (Join-Path $parent 'versions') -PathType Container)) {
    $kind = 'versioned'; $root = $parent
  } elseif ((Split-Path -Leaf $parent) -eq 'versions' -and (Test-Path -LiteralPath (Join-Path (Split-Path -Parent $parent) 'update-state.json'))) {
    $kind = 'versioned'; $root = Split-Path -Parent $parent
  } elseif (-not $man) {
    $kind = 'source'
  } elseif ((Test-Path -LiteralPath (Join-Path $parent 'install.json')) -and (Test-Path -LiteralPath (Join-Path $parent 'manifest.json'))) {
    $kind = 'scoop'
  }
  # A versioned -PackageDir is often root\current (a junction). Work from the canonical
  # versions\<version> folder so safe-path checks see the real package, not the switch link;
  # a current link pointing anywhere else is left alone and refused as unsafe.
  if ($kind -eq 'versioned') {
    $real = Resolve-UpdRealPath $pkg
    $vdir = Split-Path -Parent $real
    if ((Split-Path -Leaf $vdir) -ceq 'versions' -and
        (Split-Path -Parent $vdir) -ceq $root -and
        (-not $man -or (Split-Path -Leaf $real) -ceq "$($man.brilliance)")) {
      $pkg = $real
    }
  }
  return [pscustomobject]@{ Kind = $kind; Package = $pkg; Root = $root; UserDir = (Join-Path $root 'user'); Version = $ver; Manifest = $man }
}

# user\settings.json: update_channel (stable | prerelease) and update_check (true | false).
function Get-UpdSettings($L) { return (Read-UpdJson (Join-Path $L.UserDir 'settings.json')) }
function Get-UpdChannel($L) {
  if ($L.Kind -eq 'scoop') { return 'stable' }
  $s = Get-UpdSettings $L
  if ($s -and "$($s.update_channel)" -eq 'prerelease') { return 'prerelease' }
  return 'stable'
}
function Test-UpdCheckOn($L) {
  if ($env:BRILLIANCE_NO_UPDATE_CHECK -eq '1') { return $false }
  $s = Get-UpdSettings $L
  if ($s -and $s.PSObject.Properties['update_check'] -and $s.update_check -eq $false) { return $false }
  return $true
}
function Set-UpdChannel($L, [string]$c) {
  $p = Join-Path $L.UserDir 'settings.json'
  $s = Read-UpdJson $p
  $backup = ''
  if (Test-Path -LiteralPath $p -PathType Leaf) {
    if (-not $s) { throw "$p is not valid JSON; fix it or remove it, then run again" }
    if ($s.PSObject.Properties['schema'] -and [int]$s.schema -gt 1) { throw "$p was written by a newer Brilliance (schema $($s.schema)); edit update_channel there by hand" }
    if (-not $s.PSObject.Properties['schema']) {
      $backup = "$p.schema-0.bak"
      $s | Add-Member -NotePropertyName schema -NotePropertyValue 1
    }
  } else { $s = [pscustomobject]@{ schema = 1 } }
  $s | Add-Member -NotePropertyName update_channel -NotePropertyValue $c -Force
  [void][IO.Directory]::CreateDirectory($L.UserDir)
  Write-UpdText $p (($s | ConvertTo-Json -Depth 6) + "`n") $backup
}

# ============================================================================== GitHub
# AN ELEVATED PROCESS TAKES ITS RELEASES FROM GITHUB ONLY. Any program of the same user can set a user
# environment variable, and an elevated PowerShell or Desktop inherits it: a release list named that
# way would choose the code that runs as administrator. So the test variables count only without
# elevation, and a token that cannot be read counts as elevated.
function Test-UpdElevated {
  try {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    return (New-Object Security.Principal.WindowsPrincipal $id).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
  } catch { return $true }
}
function Get-UpdFeed {
  if ($env:BRILLIANCE_UPDATE_API -and -not (Test-UpdElevated)) { return $env:BRILLIANCE_UPDATE_API }
  return $UpdApi
}
# With GitHub's list in use, every address asked for is https on GitHub, the assets' included.
function Assert-UpdSource([string]$uri) {
  if ((Get-UpdFeed) -cne $UpdApi) { return }
  $u = $null
  if (-not [Uri]::TryCreate($uri, [UriKind]::Absolute, [ref]$u) -or $u.Scheme -ne 'https' -or -not $u.IsDefaultPort -or
      $u.UserInfo -or $u.Host -notin 'api.github.com', 'github.com') {
    throw "'$uri' is not an https address on GitHub; refused"
  }
}
# Into $outFile, or with none returned as text: the release list never sits in the temp folder,
# where another process of the user could change it before it is read.
function Invoke-UpdGet([string]$uri, [string]$outFile, [int]$timeoutS) {
  Assert-UpdSource $uri
  $u = [Uri]$uri
  $req = @{ Uri = $uri; UseBasicParsing = $true; TimeoutSec = $timeoutS }
  if ($outFile) { $req.OutFile = $outFile }
  if ($u.Scheme -eq 'file') {
    if (-not $outFile) { return [IO.File]::ReadAllText($u.LocalPath, [Text.Encoding]::UTF8) }
    Invoke-WebRequest @req | Out-Null
    return
  }
  [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
  try {
    $got = Invoke-WebRequest @req -UserAgent $UpdAgent -Headers @{ Accept = 'application/vnd.github+json' }
    if (-not $outFile) { return [Text.Encoding]::UTF8.GetString($got.RawContentStream.ToArray()) }
  } catch [Net.WebException] {
    $r = $_.Exception.Response
    if ($r -and [int]$r.StatusCode -eq 403 -and "$($r.Headers['X-RateLimit-Remaining'])" -eq '0') {
      $reset = 0; [void][int64]::TryParse("$($r.Headers['X-RateLimit-Reset'])", [ref]$reset)
      $when = $(if ($reset) { ([DateTime]'1970-01-01').AddSeconds($reset).ToLocalTime().ToString('h:mm tt') } else { 'within the hour' })
      throw "GitHub's limit for requests without an account is used up on this network; try again after $when"
    }
    throw "could not reach $($u.Host): $($_.Exception.Message)"
  }
}
function Get-UpdReleases([int]$timeoutS) {
  $j = ConvertFrom-Json (Invoke-UpdGet (Get-UpdFeed) '' $timeoutS)
  return @($j | ForEach-Object { $_ })
}
function Get-UpdAssetPattern([string]$version, [string]$suffix) {
  return '^Brilliance-' + [regex]::Escape($version) + '-([0-9a-f]{7,40})-win64' + [regex]::Escape($suffix) + '\.zip\z'
}
# The newest release on the channel carrying this edition and variant.
function Select-UpdRelease($rels, [bool]$pre, [string]$suffix = $UpdSuffix) {
  $best = $null
  foreach ($r in $rels) {
    if ($r.draft) { continue }
    if ($r.prerelease -and -not $pre) { continue }
    $v = ConvertTo-UpdVersion "$($r.tag_name)"
    if (-not $v -or (-not $pre -and $v.Pre)) { continue }
    if ($StableFullMigration -and ($r.prerelease -isnot [bool] -or $r.draft -isnot [bool])) { continue }
    $rx = Get-UpdAssetPattern $v.Text $suffix
    $zip = @($r.assets | Where-Object { $_.name -is [string] -and $_.name -cmatch $rx }) | Select-Object -First 1
    if (-not $zip) { continue }
    $sha = @($r.assets | Where-Object { $_.name -is [string] -and $_.name -ceq "$($zip.name).sha256" }) | Select-Object -First 1
    if (-not $best -or (Compare-UpdVersion $v $best.Version) -gt 0) {
      $best = [pscustomobject]@{ Version = $v; Release = $r; Zip = $zip; Sha = $sha; Pre = [bool]$r.prerelease }
    }
  }
  return $best
}

# ============================================================================== the notice
function Get-UpdCachePath {
  if (-not $env:LOCALAPPDATA) { return $null }
  $leaf = "update-check$UpdSuffix.json"
  return (Join-Path $env:LOCALAPPDATA "Brilliance\$leaf")
}
function Invoke-UpdRefresh {
  $cp = Get-UpdCachePath
  $old = Read-UpdJson $cp
  $c = [ordered]@{ checked = (Get-UpdNow); attempted = (Get-UpdNow); ok = $false; error = ''
                   stable = $(if ($old) { $old.stable } else { $null }); prerelease = $(if ($old) { $old.prerelease } else { $null }) }
  try {
    $rels = Get-UpdReleases 5
    foreach ($ch in 'stable', 'prerelease') {
      $b = Select-UpdRelease $rels ($ch -eq 'prerelease')
      $c[$ch] = if ($b) {
        [ordered]@{ version = $b.Version.Text; prerelease = $b.Pre; asset = "$($b.Zip.name)" }
      } else { $null }
    }
    $c.ok = $true
  } catch { $c.error = "$($_.Exception.Message)" }
  if ($cp) {
    [void][IO.Directory]::CreateDirectory((Split-Path -Parent $cp))
    Write-UpdJson $cp $c
  }
}
function Invoke-UpdNotice($L) {
  if ($L.Kind -eq 'source' -or -not (Test-UpdCheckOn $L)) { return }
  $cur = Get-UpdInstalledVersion $L.Version
  if (-not $cur) { return }
  $cp = Get-UpdCachePath
  if (-not $cp) { return }
  $c = Read-UpdJson $cp
  if ($Notice -and $c) {
    $ch = Get-UpdChannel $L
    $n = $(if ($ch -eq 'prerelease') { $c.prerelease } else { $c.stable })
    $nv = $(if ($n) { ConvertTo-UpdVersion "$($n.version)" } else { $null })
    if ($nv -and $n.asset -is [string] -and $n.asset -cmatch (Get-UpdAssetPattern $nv.Text $UpdSuffix) -and
        ($ch -eq 'prerelease' -or -not ($nv.Pre -or $n.prerelease)) -and (Compare-UpdVersion $nv $cur) -gt 0) {
      $how = $(if ($L.Kind -eq 'scoop') { 'scoop update brilliance' } else { '.\Updater.exe -Update' })
      Write-Host "Brilliance $($nv.Text)$(if ($n.prerelease) { ' (pre-release)' }) is available: $how"
    }
  }
  if (-not $StartRefresh) { return }
  # At most once a day: the last attempt counts, finished or not, so a check that never ends (no
  # network, a process that exits first) is not retried at every start.
  $last = 0
  if ($c) { foreach ($k in 'checked', 'attempted') { if ($c.PSObject.Properties[$k]) { $last = [Math]::Max($last, [int64]$c.$k) } } }
  $now = Get-UpdNow
  if ($last -and $now - $last -lt 86400 -and $last - $now -lt 3600) { return }
  $mark = [ordered]@{ checked = $(if ($c -and $c.PSObject.Properties['checked']) { $c.checked } else { 0 }); attempted = $now
                      ok = $(if ($c) { $c.ok } else { $false }); error = $(if ($c) { $c.error } else { '' })
                      stable = $(if ($c) { $c.stable } else { $null }); prerelease = $(if ($c) { $c.prerelease } else { $null }) }
  [void][IO.Directory]::CreateDirectory((Split-Path -Parent $cp))
  Write-UpdJson $cp $mark
  # -WaitRefresh lets the standalone updater read the refreshed cache before it exits.
  $ps = [PowerShell]::Create()
  [void]$ps.AddCommand($PSCommandPath).AddParameter('Refresh').AddParameter('PackageDir', $L.Package)
  $h = $ps.BeginInvoke()
  $global:BrillianceUpdateRefresh = @{ PowerShell = $ps; Handle = $h }
  if ($WaitRefresh) { try { [void]$ps.EndInvoke($h) } catch { }; $ps.Dispose() }
}

# ============================================================================== the package
# What a package folder must hold, and (with -Hashes) every file as its MANIFEST.json lists it.
function Test-UpdPackage([string]$dir, [string]$ver, [switch]$Hashes) {
  $bad = New-Object System.Collections.Generic.List[string]
  foreach ($f in 'bin\radiance.exe', 'serve.ps1', 'MANIFEST.json', 'libexec\brilliance\update.ps1', 'libexec\brilliance\settings.ps1') {
    if (-not (Test-Path -LiteralPath (Join-Path $dir $f) -PathType Leaf)) { $bad.Add("no $f") }
  }
  foreach ($d in 'profiles', 'share\radiance') {
    if (-not (Test-Path -LiteralPath (Join-Path $dir $d) -PathType Container)) { $bad.Add("no $d\") }
  }
  $man = Read-UpdJson (Join-Path $dir 'MANIFEST.json')
  if (-not $man) { $bad.Add('MANIFEST.json cannot be read'); return $bad }
  $contractProblems = @(Test-UpdComponents $man)
  if ($contractProblems.Count) { return $contractProblems }
  if ("$($man.brilliance)" -ne $ver) { $bad.Add("MANIFEST.json says version '$($man.brilliance)', the release is $ver") }
  if (-not ($man.files -is [pscustomobject])) { $bad.Add('MANIFEST.json has no files object'); return $bad }
  foreach ($pr in $man.files.PSObject.Properties) {
    if (-not (Test-UpdRelative $pr.Name)) { $bad.Add("unsafe manifest path '$($pr.Name)'") }
  }
  $runtimeProblem = Test-UpdRuntimeTree $dir $man
  if ($runtimeProblem) { $bad.Add($runtimeProblem); return $bad }
  $packageVersion = ConvertTo-UpdVersion $ver
  # A declared upi package already passed the schema 2 payload and identity
  # checks above. Keep every scheduler check on the older Full layouts.
  if ($UpdEdition -eq 'full' -and -not $man.PSObject.Properties['upi'] -and
      $packageVersion -and (Compare-UpdVersion $packageVersion (ConvertTo-UpdVersion '0.4.3-0')) -ge 0) {
    $schedulerFiles = $UpdSchedulerFiles
    if ($man.goose_scheduler.delivery -eq 'optional') {
      $schedulerFiles += 'dashboard/goose_cli.py'
      if ($man.goose_scheduler.runtime -eq 'native-acp') {
        $schedulerFiles += @('dashboard/goose_cron.py', 'dashboard/goose_schedule_store.py',
                             'dashboard/goose_scheduled_run.py', 'tools/goose/goose-acp.exe')
      }
      if (-not $man.goose_scheduler.launcher_sha256 -or
          $man.goose_scheduler.launcher_sha256 -ne $man.files.'tools/goose/goose.exe' -or
          $man.goose_scheduler.executable_sha256 -notmatch '^[0-9a-f]{64}$' -or
          $man.goose_scheduler.executable_sha256 -eq $man.goose_scheduler.launcher_sha256) {
        $bad.Add('invalid optional Goose CLI identity')
      }
    } elseif ($man.goose_scheduler.delivery -eq 'bundled-acp') {
      $schedulerFiles += @('dashboard/goose_cron.py', 'dashboard/goose_schedule_store.py', 'dashboard/goose_scheduled_run.py',
                           'dashboard/goose_native_mcp.py', 'dashboard/goose_memory.py', 'dashboard/goose_tutorial.py',
                           'tools/goose/goose-acp.exe')
      if ($man.goose_scheduler.runtime -ne 'native-acp' -or
          $man.goose_scheduler.launcher_sha256 -notmatch '^[0-9a-f]{64}$' -or
          $man.goose_scheduler.launcher_sha256 -ne $man.files.'tools/goose/goose.exe' -or
          ($man.files.PSObject.Properties.Name -contains 'dashboard/goose_cli.py') -or
          $null -ne $man.goose_scheduler.PSObject.Properties['executable_sha256']) {
        $bad.Add('invalid bundled ACP scheduler identity')
      }
    }
    foreach ($rel in $schedulerFiles) {
      $p = Join-Path $dir ($rel.Replace('/', '\'))
      if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { $bad.Add("no $rel") }
      elseif (-not $man.files.$rel) { $bad.Add("$rel is not in MANIFEST.json") }
    }
    if ($man.goose_scheduler.delivery -eq 'bundled-acp') {
      $stub = Join-Path $dir 'tools\goose\goose.exe'
      if ((Test-Path -LiteralPath $stub -PathType Leaf) -and
          ((Get-Item -LiteralPath $stub).Length -le 0 -or (Get-Item -LiteralPath $stub).Length -ge 1MB)) {
        $bad.Add('tools/goose/goose.exe is not the tiny compatibility launcher')
      }
    }
  }
  # Verify all shipped code, including separate plugin homes, tools, Python and launchers.
  # Only rollback allows edited profiles and extra files from a migrated flat install.
  $listed = @{}
  foreach ($pr in $man.files.PSObject.Properties) {
    $rel = $pr.Name.Replace('/', '\')
    if (-not $Hashes -and $rel -like 'profiles\*') { continue }
    $listed[$rel.ToLowerInvariant()] = $true
    $p = Join-Path $dir $rel
    if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { $bad.Add("$rel is missing") }
    elseif ((Get-UpdSha $p) -ne "$($pr.Value)") { $bad.Add("$rel does not match MANIFEST.json") }
    if ($bad.Count -ge 8) { $bad.Add('...'); return $bad }
  }
  if ($Hashes) {
    foreach ($rel in (Get-UpdFiles $dir)) {
      if ($rel -ne 'MANIFEST.json' -and -not $listed.ContainsKey($rel.ToLowerInvariant())) { $bad.Add("$rel is not in MANIFEST.json") }
      if ($bad.Count -ge 8) { $bad.Add('...'); return $bad }
    }
  }
  return $bad
}
# Every file under a folder, relative, never entering a link; links themselves are listed with a
# trailing '\' when $Links is set (they are a user's own).
function Get-UpdFiles([string]$dir, [string[]]$skipTop = @(), [switch]$Links) {
  $out = New-Object System.Collections.Generic.List[string]
  $stack = New-Object System.Collections.Generic.Stack[string]
  $stack.Push('')
  while ($stack.Count) {
    $rel = $stack.Pop()
    $full = $(if ($rel) { Join-Path $dir $rel } else { $dir })
    foreach ($e in [IO.Directory]::GetFileSystemEntries($full)) {
      $name = [IO.Path]::GetFileName($e)
      $r = $(if ($rel) { "$rel\$name" } else { $name })
      if (-not $rel -and ($skipTop -contains $name)) { continue }
      $a = Get-UpdAttr $e
      if ($a -band $RP) { if ($Links) { $out.Add("$r\") }; continue }
      if ($a -band $DirA) { $stack.Push($r) } else { $out.Add($r) }
    }
  }
  return $out
}
# Unpack a ZIP, every entry checked to land inside the folder.
function Expand-UpdZip([string]$zip, [string]$dest) {
  Add-Type -AssemblyName System.IO.Compression.FileSystem
  [void][IO.Directory]::CreateDirectory($dest)
  $base = [IO.Path]::GetFullPath($dest).TrimEnd('\') + '\'
  $z = [IO.Compression.ZipFile]::OpenRead($zip)
  try {
    foreach ($e in $z.Entries) {
      $name = $e.FullName.Replace('/', '\')
      if (-not $name) { continue }
      $full = [IO.Path]::GetFullPath([IO.Path]::Combine($base, $name))
      if (-not $full.StartsWith($base, [StringComparison]::OrdinalIgnoreCase)) { throw "the ZIP has an entry outside its folder ($($e.FullName)); refused" }
      if ($name.EndsWith('\')) { [void][IO.Directory]::CreateDirectory($full); continue }
      [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($full))
      [IO.Compression.ZipFileExtensions]::ExtractToFile($e, $full, $false)
    }
  } finally { $z.Dispose() }
}

# ============================================================================== servers
function Get-UpdServers([string]$root) {
  $procs = @()
  $t = $(if (Test-UpdElevated) { '' } else { $env:BRILLIANCE_UPDATE_TEST_PROCS })
  if ($t) {
    foreach ($e in ($t -split ';')) {
      if (-not $e -or $e -eq 'none') { continue }
      $f = $e -split '\|', 2
      $procs += [pscustomobject]@{ Id = $f[0]; Path = $(if ($f.Count -lt 2 -or $f[1] -eq '?') { $null } else { $f[1] }); What = 'radiance.exe' }
    }
  } else {
    $svcPath = @{}
    foreach ($s in @(Get-CimInstance Win32_Service -ErrorAction SilentlyContinue | Where-Object { "$($_.PathName)" -match 'radiance\.exe' })) {
      $pn = "$($s.PathName)".Trim()
      $exe = $(if ($pn.StartsWith('"')) { $pn.Substring(1, $pn.IndexOf('"', 1) - 1) } else { $pn.Substring(0, $pn.ToLowerInvariant().IndexOf('radiance.exe') + 12) })
      if ($s.State -ne 'Stopped') { $procs += [pscustomobject]@{ Id = $s.ProcessId; Path = $exe; What = "the service $($s.Name)" } }
      if ($s.ProcessId) { $svcPath[[int]$s.ProcessId] = $exe }
    }
    foreach ($p in @(Get-CimInstance Win32_Process -Filter "Name='radiance.exe'" -ErrorAction SilentlyContinue)) {
      $path = $p.ExecutablePath
      if (-not $path -and $svcPath.ContainsKey([int]$p.ProcessId)) { $path = $svcPath[[int]$p.ProcessId] }
      $procs += [pscustomobject]@{ Id = $p.ProcessId; Path = $path; What = 'radiance.exe' }
    }
    # An active Desktop host (bin\BrillianceDashboard.exe, or the root launcher) holds DLLs
    # mapped from the version being migrated or cleaned, so it must not be running either.
    foreach ($name in 'BrillianceDashboard.exe', 'Brilliance Desktop.exe') {
      foreach ($p in @(Get-CimInstance Win32_Process -Filter "Name='$name'" -ErrorAction SilentlyContinue)) {
        $procs += [pscustomobject]@{ Id = $p.ProcessId; Path = $p.ExecutablePath; What = $name }
      }
    }
  }
  $roots = @(([IO.Path]::GetFullPath($root).TrimEnd('\') + '\'), ((Resolve-UpdRealPath $root) + '\')) | Select-Object -Unique
  $busy = @(); $unknown = @()
  foreach ($p in $procs) {
    if (-not $p.Path) { $unknown += $p; continue }
    $forms = @($p.Path, (Resolve-UpdRealPath $p.Path))
    $hit = $false
    foreach ($f in $forms) { foreach ($r in $roots) { if ("$f".StartsWith($r, [StringComparison]::OrdinalIgnoreCase)) { $hit = $true } } }
    if ($hit) { $busy += $p }
  }
  return [pscustomobject]@{ Busy = $busy; Unknown = $unknown }
}
function Assert-UpdNoServer([string]$root, [string]$action = '-Update') {
  $s = Get-UpdServers $root
  $desktop = @($s.Busy | Where-Object { $_.What -ne 'radiance.exe' -and $_.What -notlike 'the service *' })
  if ($desktop.Count) {
    $list = ($desktop | ForEach-Object { "$($_.What) (pid $($_.Id), $($_.Path))" }) -join '; '
    throw "Brilliance Desktop from this install is running: $list. Quit it first, then run $action again. Nothing was changed, and nothing is ever ended for you."
  }
  if ($s.Busy.Count) {
    $list = ($s.Busy | ForEach-Object { "$($_.What) (pid $($_.Id), $($_.Path))" }) -join '; '
    throw "a Brilliance server from this install is running: $list. Stop it first (Ctrl-C in its window, the Stop button in Desktop, or sc.exe stop <service-name> for a service), then run $action again. Nothing was changed, and nothing is ever ended for you."
  }
  if ($s.Unknown.Count) {
    $ids = ($s.Unknown | ForEach-Object { $_.Id }) -join ', '
    throw "radiance.exe is running (pid $ids) and its path cannot be read from this PowerShell, so it may be from this install. Stop it, or run $action from an elevated PowerShell so its path can be read. Nothing was changed."
  }
}

# ============================================================================== the switch
function Get-UpdState([string]$root) {
  $s = Read-UpdJson (Join-Path $root 'update-state.json')
  if (-not $s) { return [pscustomobject]@{ active = ''; previous = ''; cleanup = '' } }
  foreach ($k in 'active', 'previous', 'cleanup') { if (-not $s.PSObject.Properties[$k]) { $s | Add-Member -NotePropertyName $k -NotePropertyValue '' } }
  return $s
}
# An inactive versions\<old> can still launch the updater. Check the package to
# which recovery would point current before changing links or selecting an asset.
function Test-UpdInstalled($L) {
  Test-UpdComponents $L.Manifest
  if ($L.Kind -ne 'versioned') { return }
  $active = (Get-UpdState $L.Root).active
  if ($active) {
    if (-not (ConvertTo-UpdVersion $active)) { return 'invalid active version in update-state.json' }
    $dir = Join-Path $L.Root "versions\$active"
  } else { $dir = Join-Path $L.Root 'current' }
  if ($dir -ne $L.Package) {
    $man = Read-UpdJson (Join-Path $dir 'MANIFEST.json')
    if (-not $man) { return 'cannot read the active package MANIFEST.json' }
    Test-UpdComponents $man
  }
}
function Save-UpdState([string]$root, [string]$active, [string]$previous, [string]$cleanup) {
  Write-UpdJson (Join-Path $root 'update-state.json') ([ordered]@{ active = $active; previous = $previous; cleanup = $cleanup })
}
# current -> versions\<ver>: a new junction beside it, renamed over the old one.
function Switch-UpdCurrent([string]$root, [string]$ver) {
  $target = Join-Path $root "versions\$ver"
  if (-not (Test-Path -LiteralPath (Join-Path $target 'serve.ps1') -PathType Leaf)) { throw "internal: $target holds no package" }
  $cur = Join-Path $root 'current'; $new = Join-Path $root 'current.new'; $old = Join-Path $root 'current.old'
  if (Test-UpdLink $new) { Remove-UpdLink $new }
  New-UpdJunction $new $target
  if ($null -ne (Get-UpdAttr $cur)) {
    if (-not (Test-UpdLink $cur)) { throw "$cur is a folder, not the junction -Update makes; move it away and run again" }
    if (Test-UpdLink $old) { Remove-UpdLink $old }
    [IO.Directory]::Move($cur, $old)
  }
  [IO.Directory]::Move($new, $cur)
  if (Test-UpdLink $old) { Remove-UpdLink $old }
}
# R\bin, tools, libexec, share as junctions to current\..., left alone where a real folder is.
function Set-UpdRootLinks([string]$root) {
  Install-UpdFrontDoors $root (Join-Path $root 'current')
  foreach ($d in $UpdRootLinks) {
    $p = Join-Path $root $d
    $t = Join-Path $root "current\$d"
    if (-not (Test-Path -LiteralPath $t)) {
      # A rollback can select a package that predates docs\. Remove only our own link.
      if ($d -eq 'docs' -and (Test-UpdLink $p) -and (Get-UpdLinkTarget $p) -eq $t) { Remove-UpdLink $p }
      continue
    }
    $a = Get-UpdAttr $p
    if ($null -eq $a) { New-UpdJunction $p $t; continue }
    if ($a -band $RP) {
      # Older packages left docs available for the user's own folder or junction.
      if ($d -eq 'docs') { continue }
      if ((Get-UpdLinkTarget $p) -ne $t.TrimEnd('\')) { Remove-UpdLink $p; New-UpdJunction $p $t }
    }
  }
  # Older versions keep the guides loose in current\. This pointer stays useful
  # in both layouts and never replaces a user's own README.
  $readme = Join-Path $root 'README.txt'
  if ((Test-Path -LiteralPath (Join-Path $root 'current\README.txt')) -and $null -eq (Get-UpdAttr $readme)) {
    $pointer = @(
      'Brilliance runs local AI models on Windows 11 x64 with the AMD Radeon driver.'
      if ($UpdEdition -eq 'full') { 'Double-click Brilliance Desktop.exe for the desktop sandbox.' }
      'For the production API, run "Brilliance Server.cmd" <profile> in Command Prompt.'
      'Open current\README.txt and current\docs\ for the active quick start and guides. Older versions keep PREVIEW.md directly in current\.'
      'Keep the full active folder path within 146 characters, including \versions\<version>.'
    )
    Write-UpdText $readme (($pointer -join "`r`n") + "`r`n")
  }
}
$Forwarder = @'
#Requires -Version 5.1
# Brilliance: this install's serve.ps1, written by serve.ps1 -Update. It runs the active version,
# current\serve.ps1, with the same arguments. Your own profiles and settings are in user\.
$t = Join-Path $PSScriptRoot 'current\serve.ps1'
if (-not (Test-Path -LiteralPath $t)) { $t = Join-Path $PSScriptRoot 'current.old\serve.ps1' }
if (-not (Test-Path -LiteralPath $t)) {
  throw "no current\serve.ps1 in $PSScriptRoot; run versions\<version>\serve.ps1 -Update to repair the switch"
}
& $t @args
exit $LASTEXITCODE
'@
function Write-UpdForwarder([string]$root) {
  Write-UpdText (Join-Path $root 'serve.ps1') ($Forwarder.Replace("`r`n", "`n") + "`n")
}
function Install-UpdFrontDoors([string]$root, [string]$package) {
  foreach ($name in $UpdFrontDoors) {
    if ($UpdEdition -eq 'server' -and $name -match $UpdFullOnlyPath) { continue }
    $target = Join-Path $root $name
    $source = Join-Path $package $name
    if ((Test-Path -LiteralPath $source -PathType Leaf) -and $null -eq (Get-UpdAttr $target)) {
      # Publish only complete files. Once installed, launchers follow the active version;
      # an existing root Updater.exe is kept as-is, so an in-use updater is never replaced.
      $temp = "$target.tmp-$PID"
      try {
        [IO.File]::Copy($source, $temp, $true)
        [IO.File]::Move($temp, $target)
      } finally {
        [IO.File]::Delete($temp)
      }
    }
  }
}
# Puts the switch back where update-state.json says, after an interrupted -Update.
function Repair-UpdRoot([string]$root) {
  $st = Get-UpdState $root
  $cur = Join-Path $root 'current'
  $want = $(if ($st.active -and (Test-Path -LiteralPath (Join-Path $root "versions\$($st.active)\serve.ps1"))) { Join-Path $root "versions\$($st.active)" } else { $null })
  $have = $(if (Test-UpdLink $cur) { Get-UpdLinkTarget $cur } else { $null })
  if ($want -and $have -ne $want) {
    Write-Host "update: an earlier -Update stopped part way; current is put back to $($st.active)"
    Switch-UpdCurrent $root $st.active
  } elseif (-not $have) {
    $old = Join-Path $root 'current.old'
    if (Test-UpdLink $old) { [IO.Directory]::Move($old, $cur) }
  }
  foreach ($x in 'current.new', 'current.old') { if (Test-UpdLink (Join-Path $root $x)) { Remove-UpdLink (Join-Path $root $x) } }
  if (Test-UpdLink $cur) { Set-UpdRootLinks $root }
}
function Invoke-UpdPrune([string]$root, [string[]]$keep) {
  $vd = Join-Path $root 'versions'
  foreach ($e in [IO.Directory]::GetDirectories($vd)) {
    $n = [IO.Path]::GetFileName($e)
    if ($keep -contains $n) { continue }
    Remove-UpdTree $e
    Write-Host "update: removed versions\$n (only the active and the previous version are kept)"
  }
}

# ============================================================================== first update
# The folder's own files that the user did not change, deleted after the switch; bin, tools,
# libexec and share become junctions; a package folder still holding the user's files is renamed.
function Invoke-UpdCleanup([string]$root, [string]$fromVer) {
  $man = Read-UpdJson (Join-Path $root "versions\$fromVer\MANIFEST.json")
  if (-not $man) { throw "versions\$fromVer\MANIFEST.json cannot be read; the old files in $root were left as they are" }
  $bad = @(Test-UpdComponents $man)
  if ($bad.Count) { throw "cannot clean up versions\$fromVer ($($bad -join '; '))" }
  $userProfiles = Join-Path $root 'user\profiles'
  foreach ($pr in $man.files.PSObject.Properties) {
    $rel = $pr.Name.Replace('/', '\')
    if ($rel -eq 'serve.ps1' -or $rel -in $UpdFrontDoors -or $rel -like 'user\*') { continue }
    $p = Join-Path $root $rel
    if ((Get-UpdAttr $p) -band $RP) { continue }
    if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { continue }
    # Only through real folders: a path that runs through one of the new junctions is the package.
    if ((Resolve-UpdRealPath $p) -ne [IO.Path]::GetFullPath($p).TrimEnd('\')) { continue }
    if ((Get-UpdSha $p) -eq "$($pr.Value)") { [IO.File]::Delete($p) }
  }
  $mp = Join-Path $root 'MANIFEST.json'
  if ((Test-Path -LiteralPath $mp -PathType Leaf) -and (Get-UpdSha $mp) -eq (Get-UpdSha (Join-Path $root "versions\$fromVer\MANIFEST.json"))) { [IO.File]::Delete($mp) }
  # The user's profiles were copied to user\profiles before the switch; the originals go.
  $rootProfiles = Join-Path $root 'profiles'
  if ((Test-Path -LiteralPath $rootProfiles -PathType Container) -and -not (Test-UpdLink $rootProfiles)) {
    foreach ($f in @(Get-ChildItem -LiteralPath $rootProfiles -File -ErrorAction SilentlyContinue)) {
      $u = Join-Path $userProfiles $f.Name
      if ((Test-Path -LiteralPath $u -PathType Leaf) -and (Get-UpdSha $u) -eq (Get-UpdSha $f.FullName)) { [IO.File]::Delete($f.FullName) }
    }
  }
  # Empty folders, deepest first, never through a link.
  foreach ($top in @($UpdRootLinks + 'profiles')) {
    if ($top -eq 'docs' -and -not @($man.files.PSObject.Properties.Name -like 'docs/*').Count) { continue }
    $p = Join-Path $root $top
    if (-not (Test-Path -LiteralPath $p -PathType Container) -or (Test-UpdLink $p)) { continue }
    $dirs = @(@(Get-UpdDirs $p) | Sort-Object { $_.Length } -Descending)
    foreach ($d in @($dirs + @($p))) {
      if (-not [IO.Directory]::GetFileSystemEntries($d).Count) { [IO.Directory]::Delete($d, $false) }
    }
    if (Test-Path -LiteralPath $p) {
      $to = "$p.yours"; $i = 2
      while ($null -ne (Get-UpdAttr $to)) { $to = "$p.yours-$i"; $i++ }
      [IO.Directory]::Move($p, $to)
      Write-Host "update: kept $(Split-Path -Leaf $to)\: $top\ held files of yours (not the package's)"
    }
  }
  Set-UpdRootLinks $root
}
function Get-UpdDirs([string]$dir) {
  $out = New-Object System.Collections.Generic.List[string]
  foreach ($e in [IO.Directory]::GetDirectories($dir)) {
    if (Test-UpdLink $e) { continue }
    $out.Add($e)
    foreach ($x in (Get-UpdDirs $e)) { $out.Add($x) }
  }
  return $out
}
function Invoke-UpdMigrate($L, [string]$newDir, [string]$newVer, [string]$tmp) {
  $root = $L.Root; $oldVer = $L.Version
  if (-not (ConvertTo-UpdVersion $oldVer)) { throw "this folder's MANIFEST.json gives no release version ('$oldVer'); unzip a release package to update it" }
  Write-Host "update: first update of this folder: it becomes the install root (versions\, current, user\)"
  $files = @{}
  foreach ($pr in $L.Manifest.files.PSObject.Properties) { $files[$pr.Name.Replace('/', '\').ToLowerInvariant()] = @($pr.Name.Replace('/', '\'), "$($pr.Value)") }
  $skip = $UpdInstallState + @('Updater.exe')
  $added = New-Object System.Collections.Generic.List[string]
  $changed = New-Object System.Collections.Generic.List[string]
  foreach ($rel in (Get-UpdFiles $root $skip -Links)) {
    if ($rel -eq 'MANIFEST.json') { continue }
    $k = $rel.ToLowerInvariant()
    if (-not $files.ContainsKey($k)) { $added.Add($rel); continue }
    if ((Get-UpdSha (Join-Path $root $rel)) -ne $files[$k][1]) { $changed.Add($rel) }
  }
  # This version, copied whole for -Rollback (a file you changed is copied as it is now).
  $oldCopy = Join-Path $tmp "pkg-$oldVer"
  Remove-UpdTree $oldCopy
  Write-Host "update: copying this version ($oldVer) to versions\$oldVer, for -Rollback"
  foreach ($v in $files.Values) {
    $src = Join-Path $root $v[0]
    if (-not (Test-Path -LiteralPath $src -PathType Leaf)) { continue }
    $dst = Join-Path $oldCopy $v[0]
    [void][IO.Directory]::CreateDirectory((Split-Path -Parent $dst))
    [IO.File]::Copy($src, $dst, $true)
    if ($changed -notcontains $v[0] -and (Get-UpdSha $dst) -ne $v[1]) { throw "the copy of $($v[0]) does not match MANIFEST.json; nothing was switched" }
  }
  [IO.File]::Copy((Join-Path $root 'MANIFEST.json'), (Join-Path $oldCopy 'MANIFEST.json'), $true)
  # Your profiles, new or edited, into user\profiles.
  $up = Join-Path $root 'user\profiles'
  $mine = @(@($added) + @($changed) | Where-Object { $_ -match '^profiles\\[^\\]+\.ya?ml$' })
  foreach ($rel in $mine) {
    [void][IO.Directory]::CreateDirectory($up)
    $src = Join-Path $root $rel
    $dst = Join-Path $up (Split-Path -Leaf $rel)
    if ((Test-Path -LiteralPath $dst -PathType Leaf) -and (Get-UpdSha $dst) -ne (Get-UpdSha $src)) {
      $dst = Join-Path $up ([IO.Path]::GetFileNameWithoutExtension($rel) + ".from-$oldVer" + [IO.Path]::GetExtension($rel))
    }
    [IO.File]::Copy($src, $dst, $true)
    Write-Host "update: your profile $rel -> user\profiles\$(Split-Path -Leaf $dst)$(if ($changed -contains $rel) { ' (edited; it is used instead of the packaged one of that name)' })"
  }
  $vd = Join-Path $root 'versions'
  [void][IO.Directory]::CreateDirectory($vd)
  foreach ($v in @($oldVer, $newVer)) { Remove-UpdTree (Join-Path $vd $v) }
  [IO.Directory]::Move($oldCopy, (Join-Path $vd $oldVer))
  [IO.Directory]::Move($newDir, (Join-Path $vd $newVer))
  Switch-UpdCurrent $root $newVer
  Save-UpdState $root $newVer $oldVer $oldVer
  # THE SWITCH: this folder's serve.ps1 becomes the one that runs current\.
  $sp = Join-Path $root 'serve.ps1'
  if ($changed -contains 'serve.ps1') {
    [IO.File]::Copy($sp, (Join-Path $root 'serve.ps1.yours'), $true)
    Write-Host 'update: your edited serve.ps1 is kept as serve.ps1.yours'
  }
  Write-UpdForwarder $root
  Install-UpdFrontDoors $root (Join-Path $root 'current')
  Write-Host "update: switched to $newVer"
  # The updater requires Desktop to be closed. Interrupted migrations resume under the same lock.
  Invoke-UpdCleanup $root $oldVer
  Save-UpdState $root $newVer $oldVer ''
  $other = @($added | Where-Object { $mine -notcontains $_ })
  if ($other.Count) { Write-Host "update: left where they are (yours): $(($other | Select-Object -First 10) -join ', ')$(if ($other.Count -gt 10) { ', ...' })" }
}

# ============================================================================== -Update
# Download, SHA-256 check, GitHub asset digest check (elevated), unpack and check a release.
# $expected is the installed MANIFEST.json for -Repair: nothing is accepted unless the release
# is the exact installed version, source commit and file manifest.
function Invoke-UpdFetchChecked($b, [string]$v, [string]$tmp, $expected = $null, $installed = $null) {
  $zipPath = Join-Path $tmp "$($b.Zip.name)"
  $shaPath = "$zipPath.sha256"
  $newDir = Join-Path $tmp "pkg-$v"
  function Remove-UpdFetchTemp {
    if (Test-Path -LiteralPath $newDir) { Remove-UpdTree $newDir }
    if (Test-Path -LiteralPath $zipPath -PathType Leaf) { [IO.File]::Delete($zipPath) }
    if (Test-Path -LiteralPath $shaPath -PathType Leaf) { [IO.File]::Delete($shaPath) }
  }
  Invoke-UpdGet "$($b.Sha.browser_download_url)" $shaPath 30
  $line = [IO.File]::ReadAllText($shaPath)
  if ($line -notmatch '^\s*([0-9A-Fa-f]{64})(?:\s+\*?(\S+))?') { throw "$($b.Zip.name).sha256 holds no SHA-256; refused" }
  $want = $Matches[1].ToLowerInvariant()
  if ($Matches[2] -and $Matches[2] -ne "$($b.Zip.name)") { throw "$($b.Zip.name).sha256 names another file ($($Matches[2])); refused" }
  if ($StableFullMigration -and ($b.Zip.digest -isnot [string] -or $b.Zip.digest -cne "sha256:$want")) {
    throw 'stable Full migration requires a matching GitHub SHA-256 asset digest'
  }
  Write-Host "update: downloading $($b.Zip.name)"
  Invoke-UpdGet "$($b.Zip.browser_download_url)" $zipPath 60
  $got = Get-UpdSha $zipPath
  if ($got -ne $want) { Remove-UpdFetchTemp; throw "the download's SHA-256 is $got, and the release's .sha256 says $want; refused, nothing was changed" }
  $digest = "$(Get-UpdProp $b.Zip 'digest')"
  $hasDigest = $digest -match '^sha256:([0-9a-f]{64})$'
  if (-not $hasDigest -and (Test-UpdElevated)) {
    Remove-UpdFetchTemp; throw "elevated updates require GitHub's SHA-256 asset digest; refused, nothing was changed"
  }
  if ($hasDigest -and $digest -ne "sha256:$got") {
    Remove-UpdFetchTemp; throw "the download's SHA-256 is $got, and GitHub's digest for the asset is $($Matches[1]); refused, nothing was changed"
  }
  Write-Host "update: SHA-256 checked ($got)"
  Expand-UpdZip $zipPath $newDir
  [IO.File]::Delete($zipPath)
  $bad = @(Test-UpdPackage $newDir $v -Hashes)
  $newMan = Read-UpdJson (Join-Path $newDir 'MANIFEST.json')
  if (-not $newMan) { $bad += 'MANIFEST.json cannot be read' }
  else {
    if (-not $UpdVariant -and -not $newMan.PSObject.Properties['edition']) {
      $bad += 'the downloaded package must declare its edition'
    }
    # Verification and rollback accept both reviewed tuples. A forward
    # update must use the current one and repair must preserve the old one.
    $newSplit = Test-UpdIntEq $newMan.components.schema 2
    $oldSplit = Test-UpdIntEq $expected.components.schema 2
    if ($expected -and ($oldSplit -or $newSplit)) {
      if (-not ($oldSplit -and $newSplit -and
          (Test-UpdStringMap $newMan.components.provider_versions (Get-UpdReviewedVersions $expected.components)))) {
        $bad += 'the release provider versions disagree with the installed build'
      }
    } elseif ($newSplit -and -not (Test-UpdStringMap $newMan.components.provider_versions $UpdProviderVersions)) {
      $bad += 'an update requires current provider versions'
    }
    if ($StableFullMigration) {
      # Test-UpdPackage validated the contents of every declared contract.
      # Migration also requires the contracts optional on older installations.
      if ($newMan.edition -cne 'full' -or -not $newMan.PSObject.Properties['upi'] -or
          -not (Get-UpdProductField $newMan)) {
        $bad += 'stable Full migration requires Full with upi and all four products'
      }
      $commit = Get-UpdProp $newMan 'source_commit'
      $asset = [regex]::Match($b.Zip.name, (Get-UpdAssetPattern $v '-full'))
      if ($newMan.brilliance -cne $v -or "$($newMan.package).zip" -cne $b.Zip.name -or
          $newMan.source_dirty -isnot [bool] -or $newMan.source_dirty -or
          $commit -isnot [string] -or $commit -cnotmatch '^[0-9a-f]{40}\z' -or
          -not $asset.Success -or -not $commit.StartsWith($asset.Groups[1].Value, [StringComparison]::Ordinal)) {
        $bad += 'stable Full migration requires a clean source snapshot matching the release asset'
      }
    }
    # Never let a new release drop the active installation's ownership checks.
    # Repair and rollback can still target Goose and componentless releases.
    if ($installed -and $installed.PSObject.Properties['upi'] -and -not $newMan.PSObject.Properties['upi']) {
      $bad += 'missing upi contract'
    }
    if ((Get-UpdProductField $installed) -and (Get-UpdFileProp $installed.files.PSObject.Properties $UpdManager) -and
        -not (Get-UpdFileProp $newMan.files.PSObject.Properties $UpdManager)) {
      $bad += 'missing Server product manager'
    }
    if ($installed.components -and $newMan.components) {
      if ($installed.components.schema -eq 2 -and $newMan.components.schema -eq 1) {
        $bad += 'cannot downgrade components schema'
      }
      foreach ($key in 'providers', 'products') {
        if ($installed.components.PSObject.Properties[$key] -and -not $newMan.components.PSObject.Properties[$key]) {
          $bad += "missing components.$key contract"
        }
      }
    }
    if (-not $newMan.PSObject.Properties['components']) {
      if ($installed -and $installed.PSObject.Properties['components']) { $bad += 'missing components contract' }
      if (-not $expected -and @($newMan.files.PSObject.Properties.Name -match $UpdRetiredPath).Count) {
        $bad += 'retired provider files'
      }
    }
    if ($expected) {
      $rx = Get-UpdAssetPattern $v $UpdSuffix
      if ("$($b.Zip.name)" -notmatch $rx) {
        $bad += 'the release asset does not identify its source build'
      } else {
        $assetCommit = $Matches[1]
        $wantCommit = "$(Get-UpdProp $expected 'source_commit')"
        if ($wantCommit -notmatch '^[0-9a-f]{40}$' -or
            -not $wantCommit.StartsWith($assetCommit, [StringComparison]::OrdinalIgnoreCase)) {
          $bad += 'the release asset is not the installed source commit'
        }
      }
      if ("$(Get-UpdProp $newMan 'brilliance')" -cne "$(Get-UpdProp $expected 'brilliance')") {
        $bad += 'the release version disagrees with the installed version'
      }
      if ("$(Get-UpdProp $newMan 'source_commit')" -cne "$(Get-UpdProp $expected 'source_commit')") {
        $bad += 'the release source_commit disagrees with the installed build'
      }
      $ew = Get-UpdProp $expected 'source_dirty'
      $nw = Get-UpdProp $newMan 'source_dirty'
      $wantDirty = ($ew -is [bool] -and $ew)
      $gotDirty = ($nw -is [bool] -and $nw)
      if ($wantDirty -ne $gotDirty) { $bad += 'the release source_dirty disagrees with the installed build' }
      $ef = Get-UpdProp $expected 'files'
      $nf = Get-UpdProp $newMan 'files'
      if ($null -eq $ef -or $null -eq $nf -or
          -not ($ef -is [pscustomobject]) -or -not ($nf -is [pscustomobject])) {
        $bad += 'the release file manifest cannot be compared with the installed one'
      } else {
        $wantKeys = @($ef.PSObject.Properties | ForEach-Object { "$($_.Name)=$($_.Value)" })
        $gotKeys = @($nf.PSObject.Properties | ForEach-Object { "$($_.Name)=$($_.Value)" })
        [Array]::Sort($wantKeys, [StringComparer]::Ordinal)
        [Array]::Sort($gotKeys, [StringComparer]::Ordinal)
        $same = ($wantKeys.Count -eq $gotKeys.Count)
        for ($i = 0; $same -and $i -lt $wantKeys.Count; $i++) { if ($wantKeys[$i] -cne $gotKeys[$i]) { $same = $false } }
        if (-not $same) { $bad += 'the release file manifest disagrees with the installed one' }
      }
    }
  }
  if ($bad.Count) { Remove-UpdFetchTemp; throw "the package does not hold together ($($bad -join '; ')); refused, nothing was changed" }
  Write-Host "update: unpacked and checked against its MANIFEST.json"
  return $newDir
}

function Invoke-UpdUpdate($L) {
  switch ($L.Kind) {
    'source' { throw 'this is a source checkout, not a package: update it with git and win\build.ps1' }
    'scoop' { throw 'Scoop installed this copy: update it with "scoop update brilliance"' }
  }
  $cur = Get-UpdInstalledVersion $L.Version
  if (-not $cur) { throw "this package's MANIFEST.json gives no release version ('$($L.Version)'): -Update updates a released package" }
  $activeProblems = @(Test-UpdInstalled $L)
  if ($activeProblems.Count) {
    throw "incompatible component contract in the installed package: $($activeProblems -join '; '); refused, nothing was changed"
  }
  $root = $L.Root
  if (($env:BRILLIANCE_UPDATE_API -or $env:BRILLIANCE_UPDATE_TEST_PROCS) -and (Test-UpdElevated)) {
    Write-Host "update: elevated: BRILLIANCE_UPDATE_API and BRILLIANCE_UPDATE_TEST_PROCS are for tests and ignored here; releases come from $UpdApi"
  }
  if ($Channel) {
    if ($Channel -notin 'stable', 'prerelease') { throw "-Channel takes stable or prerelease, not '$Channel'" }
    if (-not $WhatIf) { Set-UpdChannel $L $Channel; Write-Host "update: channel $Channel saved in $(Join-Path $L.UserDir 'settings.json')" }
  }
  $chan = $(if ($StableFullMigration) { 'stable' } elseif ($Channel) { $Channel } else { Get-UpdChannel $L })
  $pre = $Prerelease -or $chan -eq 'prerelease'
  if ($WhatIf) {
    $s = Get-UpdServers $root
    if ($s.Busy.Count -or $s.Unknown.Count) { Write-Host 'update: -WhatIf: a Brilliance server or Desktop that may be from this install is running; a real -Update would refuse until it stops' }
  } else { Assert-UpdNoServer $root }

  $lockPath = Join-Path $root '.update.lock'
  $lock = $null
  if (-not $WhatIf) {
    try { $lock = [IO.File]::Open($lockPath, [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None) }
    catch { throw "another -Update of $root is running" }
  }
  try {
    $activeName = $L.Version
    if ($L.Kind -eq 'versioned') {
      if (-not $WhatIf) {
        Repair-UpdRoot $root
        $st = Get-UpdState $root
        if ($st.cleanup) { Write-Host "update: finishing the first update's clean-up of $root"; Invoke-UpdCleanup $root $st.cleanup; Save-UpdState $root $st.active $st.previous '' }
      } else {
        $st = Get-UpdState $root
      }
      # Compare and report against the active version (update-state.json), not the folder this
      # script runs from: -Update can be started straight from an inactive versions\<old>.
      $activeName = "$($st.active)"
      if (-not $activeName -or -not (Test-Path -LiteralPath (Join-Path $root "versions\$activeName\serve.ps1") -PathType Leaf)) {
        $curMan = Read-UpdJson (Join-Path $root 'current\MANIFEST.json')
        $activeName = $(if ($curMan -and "$($curMan.brilliance)") { "$($curMan.brilliance)" } else { $L.Version })
      }
      $activeCur = Get-UpdInstalledVersion $activeName
      if ($activeCur) { $cur = $activeCur }
    }
    if ($Rollback) { Invoke-UpdRollback $L; return }

    $rels = Get-UpdReleases 15
    $b = Select-UpdRelease $rels $pre
    $what = $(if ($pre) { 'stable and pre-release' } else { 'stable' })
    if (-not $b -or (Compare-UpdVersion $b.Version $cur) -le 0) {
      if ($StableFullMigration) { throw 'no newer stable Full package is available for migration' }
      if ($UpdEdition -eq 'server') {
        $full = Select-UpdRelease $rels $pre $(if ($UpdSuffix -eq '-server-cpu') { '-cpu' } else { '-full' })
        if ($full -and (Compare-UpdVersion $full.Version $cur) -gt 0) {
          throw "release $($full.Version.Text) has no matching Server package (-win64$UpdSuffix.zip). This install stays on Server."
        }
      }
      Write-Host "update: Brilliance $($cur.Text) is up to date ($what releases$(if ($b) { "; the newest is $($b.Version.Text)" }))"
      return
    }
    $v = $b.Version.Text
    Write-Host "update: Brilliance $($cur.Text) -> $v$(if ($b.Pre) { ' (pre-release)' }), $($b.Release.html_url)"
    Write-Host "update: package $($b.Zip.name), $([Math]::Round([double]$b.Zip.size / 1MB, 1)) MiB"
    if ($WhatIf) {
      $first = $L.Kind -eq 'flat'
      Write-Host "update: -WhatIf: nothing was downloaded or changed. -Update would:"
      Write-Host "     download it and $($b.Zip.name).sha256, and refuse on a mismatch"
      Write-Host "     unpack it to $root\versions\$v and check every file against its MANIFEST.json"
      if ($first) { Write-Host "     (first update) copy this version to versions\$($cur.Text), your profiles to user\profiles, then update the launchers and remove unchanged files from the old layout" }
      Write-Host "     switch current to versions\$v; keep versions\$($cur.Text) for -Rollback"
      return
    }
    if (-not $b.Sha) { throw "the release $v publishes no $($b.Zip.name).sha256, so the package cannot be checked; refused" }
    $free = (New-Object IO.DriveInfo ([IO.Path]::GetPathRoot([IO.Path]::GetFullPath($root)))).AvailableFreeSpace
    $need = [int64]$b.Zip.size * 4 + 256MB
    if ($free -lt $need) { throw "the drive of $root has $([Math]::Round($free / 1GB, 1)) GiB free; the update needs about $([Math]::Round($need / 1GB, 1)) GiB" }

    $tmp = Join-Path $root '.update-tmp'
    Remove-UpdTree $tmp
    [void][IO.Directory]::CreateDirectory($tmp)
    try {
      $installed = $L.Manifest
      if ($activeName -ne $L.Version) {
        $installed = Read-UpdJson (Join-Path $root "versions\$activeName\MANIFEST.json")
        if (-not $installed) { throw 'cannot read the active package MANIFEST.json' }
      }
      $newDir = Invoke-UpdFetchChecked $b $v $tmp -installed $installed
    }
    catch { Remove-UpdTree $tmp; throw }

    $prevKeep = $cur.Text
    if ($L.Kind -eq 'flat') {
      Invoke-UpdMigrate $L $newDir $v $tmp
    } else {
      $st = Get-UpdState $root
      $active = $(if ($st.active -and (Test-Path -LiteralPath (Join-Path $root "versions\$($st.active)\serve.ps1") -PathType Leaf)) { $st.active } else { $activeName })
      $vd = Join-Path $root "versions\$v"
      if ($v -eq $active) { throw "internal: $v is already active" }
      Remove-UpdTree $vd
      [IO.Directory]::Move($newDir, $vd)
      Switch-UpdCurrent $root $v
      Save-UpdState $root $v $active ''
      Set-UpdRootLinks $root
      Write-Host "update: switched to $v"
      $prevKeep = $active
    }
    Invoke-UpdPrune $root @($v, $prevKeep)
    Remove-UpdTree $tmp
    Write-Host "update: Brilliance $v is active. -Update -Rollback returns to $prevKeep."
  } finally {
    if ($lock) { $lock.Dispose(); Remove-Item -LiteralPath $lockPath -Force -ErrorAction SilentlyContinue }
  }
}
function Invoke-UpdRollback($L) {
  if ($L.Kind -ne 'versioned') { throw 'nothing to roll back to: this folder has not been updated yet (-Rollback switches back after an -Update)' }
  $root = $L.Root
  $st = Get-UpdState $root
  $prev = "$($st.previous)"
  if (-not $prev -or -not (Test-Path -LiteralPath (Join-Path $root "versions\$prev\serve.ps1") -PathType Leaf)) { throw 'there is no previous version in versions\ to switch back to' }
  $bad = @(Test-UpdPackage (Join-Path $root "versions\$prev") $prev | Where-Object { $_ -notlike 'no libexec\brilliance\*' })
  if ($bad.Count) { throw "versions\$prev does not hold together ($($bad -join '; ')); not switched" }
  $active = $(if ($st.active) { $st.active } else { $L.Version })
  Switch-UpdCurrent $root $prev
  Save-UpdState $root $prev $active ''
  Set-UpdRootLinks $root
  Write-Host "update: switched back to $prev; -Update -Rollback again returns to $active"
}

# ============================================================================== -Inspect, -Verify, -Repair
function Get-UpdComponentSummary($man, $problems) {
  $out = [ordered]@{ status = 'legacy'; schema = $null; individual_updates = $null;
                     engine_api = $null; catalog_schema = $null; abi = $null; providers = $null; provider_versions = $null;
                     compatible = (@($problems).Count -eq 0); items = [ordered]@{};
                     problems = @($problems) }
  if ($null -eq $man -or -not ($man -is [pscustomobject])) { $out.status = 'missing'; return $out }
  $c = Get-UpdProp $man 'components'
  if ($null -eq $c) { return $out }
  $out.status = 'contract'
  $out.schema = Get-UpdProp $c 'schema'
  $out.individual_updates = Get-UpdProp $c 'individual_updates'
  $out.providers = Get-UpdProp $c 'providers'
  $out.provider_versions = Get-UpdProp $c 'provider_versions'
  $out.engine_api = Get-UpdProp $c 'engine_api'
  $out.catalog_schema = Get-UpdProp $c 'catalog_schema'
  $out.abi = Get-UpdProp $c 'abi'
  $items = Get-UpdProp $c 'items'
  if ($items -is [pscustomobject]) {
    foreach ($ip in $items.PSObject.Properties) {
      $it = $ip.Value
      $ps = Get-UpdProp $it 'paths'
      $out.items[$ip.Name] = [ordered]@{
        version = $(Get-UpdProp $it 'version')
        requires = $(Get-UpdProp $it 'requires')
        compatibility = $(Get-UpdProp $it 'compatibility')
        paths = $(if ($ps -is [array]) { @($ps).Count } else { 0 })
        content = $(Get-UpdProp $it 'content')
      }
    }
  }
  return $out
}
function Get-UpdRollbackSummary($L) {
  $info = [ordered]@{ available = $false; valid = $false; version = ''; package = ''; reason = '' }
  if ($L.Kind -ne 'versioned') { $info.reason = 'no whole-install rollback in this layout'; return $info }
  $prev = "$(Get-UpdProp (Get-UpdState $L.Root) 'previous')"
  $info.version = $prev
  if (-not $prev) { $info.reason = 'no previous version in update-state.json'; return $info }
  $dir = Join-Path $L.Root "versions\$prev"
  $info.package = $dir
  if ((Test-UpdLink $dir) -or -not (Test-Path -LiteralPath (Join-Path $dir 'MANIFEST.json') -PathType Leaf)) {
    $info.reason = 'the previous version folder is missing or linked'; return $info
  }
  $bad = @(Test-UpdPackage $dir $prev | Where-Object { $_ -notlike 'no libexec\brilliance\*' })
  if ($bad.Count) { $info.reason = "the previous version does not hold together: $($bad -join '; ')"; return $info }
  $info.available = $true; $info.valid = $true
  return $info
}
# Local read-only summary for the standalone Updater.exe: one compact JSON line on stdout.
function Invoke-UpdInspect($L) {
  [Console]::OutputEncoding = $Utf8
  $man = $L.Manifest
  $problems = @()
  if ($man) { $problems = @(Test-UpdInstalled $L) } else { $problems = @('MANIFEST.json cannot be read') }
  $srv = Get-UpdServers $L.Root
  $curLink = Join-Path $L.Root 'current'
  $out = [ordered]@{
    ok = ($problems.Count -eq 0)
    root = $L.Root; package = $L.Package; layout = $L.Kind; version = $L.Version
    edition = $UpdEdition; variant = $UpdVariant
    source_commit = $(if ($man) { "$(Get-UpdProp $man 'source_commit')" } else { '' })
    channel = $(Get-UpdChannel $L)
    components = $(Get-UpdComponentSummary $man $problems)
    managed = $(if ($man -and $man.files) { @($man.files.PSObject.Properties).Count } else { 0 })
    rollback = $(Get-UpdRollbackSummary $L)
    servers = [ordered]@{
      busy = @($srv.Busy | ForEach-Object { "$($_.What) (pid $($_.Id))" })
      unknown = @($srv.Unknown | ForEach-Object { "pid $($_.Id)" })
    }
    current_link = $(if (Test-UpdLink $curLink) { Get-UpdLinkTarget $curLink } else { '' })
    problems = @($problems)
  }
  if (Get-UpdProductField $man) { $out.products = $man.components.products }
  if ($L.Kind -eq 'versioned' -and (Test-UpdLink $curLink)) {
    $ct = Resolve-UpdRealPath $curLink
    $cvdir = Split-Path -Parent $ct
    $cm = Read-UpdJson (Join-Path $ct 'MANIFEST.json')
    if ((Split-Path -Leaf $cvdir) -cne 'versions' -or (Split-Path -Parent $cvdir) -cne $L.Root -or
        -not $cm -or (Split-Path -Leaf $ct) -cne "$($cm.brilliance)") {
      $problems += 'the current link points outside versions\<version>'
      $out.ok = $false
      $out.problems = @($problems)
    }
  }
  if (-not (Test-UpdSafePath $L.Package 'MANIFEST.json' -AllowMissing)) {
    $problems += 'the active package path or an ancestor is linked or unsafe'
    $out.ok = $false
    $out.problems = @($problems)
  }
  [Console]::Out.WriteLine(($out | ConvertTo-Json -Depth 6 -Compress))
  return $(if ($out.ok) { 0 } else { 1 })
}
# Local read-only managed file check: extra user files are tolerated, declared components
# contracts must validate, and unsafe or linked managed paths are reported as problems.
function Invoke-UpdVerify($L) {
  [Console]::OutputEncoding = $Utf8
  $out = [ordered]@{ ok = $false; status = 'failed'; root = $L.Root; package = $L.Package;
                     layout = $L.Kind; version = $L.Version; edition = $UpdEdition; variant = $UpdVariant;
                     components = $null; managed = 0; verified = 0; missing = @();
                     corrupt = @(); unsafe = @(); links = @(); unmanaged = 0; problems = @() }
  $man = $L.Manifest
  if (-not $man) {
    $out.problems = @('MANIFEST.json cannot be read')
    [Console]::Out.WriteLine(($out | ConvertTo-Json -Depth 6 -Compress))
    return 1
  }
  $compProblems = @(Test-UpdInstalled $L)
  $out.components = Get-UpdComponentSummary $man $compProblems
  if (Get-UpdProductField $man) { $out.products = $man.components.products }
  $problems = New-Object System.Collections.Generic.List[string]
  foreach ($cp in $compProblems) { $problems.Add([string]$cp) }
  if (-not (Test-UpdSafePath $L.Package 'MANIFEST.json' -AllowMissing)) {
    $problems.Add('the active package path or an ancestor is linked or unsafe')
  }
  if (-not ($man.files -is [pscustomobject])) {
    $problems.Add('MANIFEST.json has no files object')
  } else {
    $fileProps = $man.files.PSObject.Properties
    $out.managed = @($fileProps).Count
    $runtimeProblem = Test-UpdRuntimeTree $L.Package $man
    if ($runtimeProblem) { $problems.Add($runtimeProblem) }
    $listed = @{}
    foreach ($pr in $fileProps) {
      $rel = $pr.Name
      $want = "$($pr.Value)"
      $listed[$rel.Replace('/', '\').ToLowerInvariant()] = $true
      if (-not (Test-UpdRelative $rel)) {
        $out.unsafe += $rel
        $problems.Add("unsafe manifest path: $rel")
        continue
      }
      if (-not (Test-UpdSafePath $L.Package $rel -AllowMissing)) {
        $out.links += $rel
        $problems.Add("unsafe or linked managed path: $rel")
        continue
      }
      $full = Join-Path $L.Package $rel.Replace('/', '\')
      if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
        $out.missing += $rel
        $problems.Add("missing: $rel")
        continue
      }
      $got = Get-UpdSha $full
      if ($got -cne $want) {
        $out.corrupt += [ordered]@{ path = $rel; expected = $want; actual = $got }
        $problems.Add("corrupt: $rel")
      } else { $out.verified++ }
    }
    $unmanaged = 0
    foreach ($rel in (Get-UpdFiles $L.Package @('user'))) {
      if ($rel -ceq 'MANIFEST.json' -or $rel -ceq 'update-state.json' -or $rel.EndsWith('\')) { continue }
      if (-not $listed.ContainsKey($rel.ToLowerInvariant())) { $unmanaged++ }
    }
    $out.unmanaged = $unmanaged
  }
  $out.problems = @($problems.ToArray())
  $out.ok = ($problems.Count -eq 0)
  $out.status = $(if ($out.ok) { 'ok' } else { 'failed' })
  [Console]::Out.WriteLine(($out | ConvertTo-Json -Depth 6 -Compress))
  return $(if ($out.ok) { 0 } else { 1 })
}
# Full-install repair from the exact installed release ZIP on the official feed. Only managed
# files listed in MANIFEST.json are replaced; changed ones are backed up under user\repair-backup.
function Invoke-UpdRepair($L) {
  if ($L.Kind -notin @('flat', 'versioned')) {
    throw "-Repair needs an installed flat or versioned package (this is $($L.Kind))"
  }
  $man = $L.Manifest
  if (-not $man) { throw "-Repair needs a readable MANIFEST.json in $($L.Package)" }
  $bad = @(Test-UpdInstalled $L)
  if ($bad.Count) {
    throw "incompatible component contract in the installed package: $($bad -join '; '); refused, nothing was changed"
  }
  if (-not (Test-UpdSafePath $L.Package 'MANIFEST.json' -AllowMissing)) {
    throw '-Repair refuses a linked or unsafe MANIFEST.json; nothing was changed'
  }
  if (-not ($man.files -is [pscustomobject]) -or -not @($man.files.PSObject.Properties).Count) {
    throw '-Repair needs an installed MANIFEST.json with a file manifest; refused, nothing was changed'
  }
  $version = "$(Get-UpdProp $man 'brilliance')"
  $curVer = ConvertTo-UpdVersion $version
  $commit = "$(Get-UpdProp $man 'source_commit')"
  if (-not $curVer -or $commit -notmatch '^[0-9a-f]{40}$') {
    throw '-Repair needs a release version and 40-hex source_commit in MANIFEST.json; refused, nothing was changed'
  }
  foreach ($pr in $man.files.PSObject.Properties) {
    if (-not (Test-UpdRelative $pr.Name) -or -not (Test-UpdShaHex "$($pr.Value)")) {
      throw "-Repair refuses an invalid manifest entry: $($pr.Name); nothing was changed"
    }
    if (-not (Test-UpdSafePath $L.Package $pr.Name -AllowMissing)) {
      throw "-Repair refuses an unsafe, linked or hard-linked managed path: $($pr.Name); nothing was changed"
    }
  }
  Assert-UpdNoServer $L.Root '-Repair'
  $lockPath = Join-Path $L.Root '.update.lock'
  if (Test-UpdLink $lockPath) { throw "-Repair refuses a linked $lockPath; nothing was changed" }
  if ($null -ne (Get-UpdAttr $lockPath)) {
    try {
      if ((Get-UpdHardLinkCount $lockPath) -gt 1) {
        throw "-Repair refuses a hard-linked $lockPath; nothing was changed"
      }
    } catch {
      if ("$($_.Exception.Message)" -like '*hard-linked*') { throw }
      throw "-Repair cannot inspect $lockPath; nothing was changed"
    }
  }
  try { $lock = [IO.File]::Open($lockPath, [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None) }
  catch { throw "another update or repair of $($L.Root) is running; nothing was changed" }
  try {
    $rels = Get-UpdReleases 15
    $exact = @($rels | Where-Object {
      if ($_.draft) { return $false }
      $v = ConvertTo-UpdVersion "$($_.tag_name)"
      return ($null -ne $v -and $v.Text -ceq $version)
    })
    $b = Select-UpdRelease $exact ((Get-UpdChannel $L) -eq 'prerelease')
    if (-not $b -or -not $b.Sha) {
      throw "-Repair could not find the exact installed release $version ($commit) with its .sha256 on the official feed; refused, nothing was changed"
    }
    $workRoot = Join-Path $L.Root '.update-tmp'
    if (-not (Test-UpdSafePath $L.Root '.update-tmp' -AllowMissing)) {
      throw '-Repair refuses a linked .update-tmp; nothing was changed'
    }
    $tmpCreated = -not (Test-Path -LiteralPath $workRoot -PathType Container)
    [void][IO.Directory]::CreateDirectory($workRoot)
    $stamp = [DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss')
    $work = Join-Path $workRoot "repair-$version-$stamp-$PID"
    $n = 1
    while (Test-Path -LiteralPath $work) { $work = Join-Path $workRoot "repair-$version-$stamp-$PID-$n"; $n++ }
    [void][IO.Directory]::CreateDirectory($work)
    try {
      $staged = Invoke-UpdFetchChecked $b $version $work $man
      $fileProps = $man.files.PSObject.Properties
      $need = New-Object System.Collections.Generic.List[object]
      foreach ($pr in $fileProps) {
        $rel = $pr.Name
        $want = "$($pr.Value)"
        $src = Join-Path $staged $rel.Replace('/', '\')
        if (-not (Test-Path -LiteralPath $src -PathType Leaf) -or (Get-UpdSha $src) -cne $want) {
          throw "-Repair refused: the release package does not match the installed file $rel"
        }
        $full = Join-Path $L.Package $rel.Replace('/', '\')
        $a = Get-UpdAttr $full
        if ($null -ne $a) {
          if (($a -band $RP) -or ($a -band $DirA)) { throw "-Repair refuses a linked or directory managed path: $rel" }
          if ((Get-UpdSha $full) -ceq $want) { continue }
        }
        $need.Add([pscustomobject]@{ Rel = $rel; Full = $full; Source = $src; Expected = $want;
                                     Existed = ($null -ne $a) })
      }
      if (-not $need.Count) {
        Write-Host "update: repair checked $(@($fileProps).Count) managed files; all intact"
        return
      }
      $userRel = Join-Path $L.UserDir 'repair-backup'
      if (-not (Test-UpdSafePath $L.Root 'user\repair-backup' -AllowMissing)) {
        throw '-Repair refuses a linked backup location under user\repair-backup; nothing was changed'
      }
      [void][IO.Directory]::CreateDirectory($userRel)
      $backupDir = Join-Path $userRel "$version-$stamp"
      $n = 1
      while (Test-Path -LiteralPath $backupDir) { $backupDir = Join-Path $userRel "$version-$stamp-$n"; $n++ }
      [void][IO.Directory]::CreateDirectory($backupDir)
      $undo = New-Object System.Collections.Generic.List[object]
      try {
        foreach ($item in $need) {
          if (-not (Test-UpdSafePath $L.Package $item.Rel -AllowMissing)) {
            throw "-Repair refuses an unsafe managed path: $($item.Rel)"
          }
          $bk = Join-Path $backupDir $item.Rel.Replace('/', '\')
          [void][IO.Directory]::CreateDirectory((Split-Path -Parent $item.Full))
          if ($item.Existed) {
            [void][IO.Directory]::CreateDirectory((Split-Path -Parent $bk))
            # Atomic swap: staged file takes the target's place, changed file becomes its backup.
            [IO.File]::Replace($item.Source, $item.Full, $bk)
          } else {
            [IO.File]::Move($item.Source, $item.Full)
          }
          $undo.Add($item)
        }
        foreach ($item in $need) {
          if ((Get-UpdSha $item.Full) -cne $item.Expected) {
            throw "-Repair check failed for $($item.Rel) after replacement"
          }
        }
      } catch {
        $err = "$($_.Exception.Message)"
        $undoFailed = $false
        for ($i = $undo.Count - 1; $i -ge 0; $i--) {
          $item = $undo[$i]
          $bk = Join-Path $backupDir $item.Rel.Replace('/', '\')
          try {
            if ($item.Existed) {
              [IO.File]::Replace($bk, $item.Full, "$bk.undo")
            } elseif (Test-Path -LiteralPath $item.Full -PathType Leaf) {
              [IO.File]::Delete($item.Full)
            }
          } catch { $undoFailed = $true }
        }
        if ($undoFailed) { throw "$err; undo failed, backups were kept in $backupDir" }
        Remove-UpdTree $backupDir
        throw $err
      }
      $changed = @($need | Where-Object { $_.Existed }).Count
      Write-Host "update: repair restored $($need.Count) of $(@($fileProps).Count) managed files from $($b.Zip.name)"
      if ($changed) { Write-Host "update: repair backed up $changed changed file(s) to $backupDir" }
    } finally {
      Remove-UpdTree $work
      if ($tmpCreated -and (Test-Path -LiteralPath $workRoot -PathType Container)) {
        try {
          if (-not @([IO.Directory]::GetFileSystemEntries($workRoot)).Count) {
            [IO.Directory]::Delete($workRoot, $false)
          }
        } catch { }
      }
    }
  } finally {
    if ($lock) { $lock.Dispose(); Remove-Item -LiteralPath $lockPath -Force -ErrorAction SilentlyContinue }
  }
}

# The bootstrap dot-sources the packaged helpers to recover the previous Full
# installation. Do not dispatch a command or exit the caller in library mode.
$UpdEdition = 'full'
$UpdVariant = ''
$UpdSuffix = '-full'
if ($MyInvocation.InvocationName -eq '.') { return }

# ============================================================================== main
if ($StableFullMigration -and (-not $PackageDir -or $PSBoundParameters.Count -ne 2 -or $args.Count)) {
  throw '-StableFullMigration requires -PackageDir and takes no other switches'
}
# Exclusive modes: validate before -Refresh or -Notice dispatch so bad combinations always fail.
$newModes = @(@($Inspect, $Verify, $Repair) | Where-Object { $_ })
if ($newModes.Count -gt 1) { throw '-Inspect, -Verify and -Repair are mutually exclusive' }
if ($newModes.Count -eq 1) {
  $other = @()
  foreach ($pair in @(@($Rollback, '-Rollback'), @($Prerelease, '-Prerelease'), @($Channel, '-Channel'),
                      @($WhatIf, '-WhatIf'), @($Notice, '-Notice'), @($StartRefresh, '-StartRefresh'),
                      @($WaitRefresh, '-WaitRefresh'), @($Refresh, '-Refresh'))) {
    if ($pair[0]) { $other += $pair[1] }
  }
  if ($other.Count) { throw "-Inspect, -Verify and -Repair take no other switches ($($other -join ', '))" }
}
# Keep the legacy variant independent of the edition. Use the same suffix for
# asset selection, the repair source check and the once-a-day notice cache.
if ($PackageDir) {
  $vm = Read-UpdJson (Join-Path $PackageDir 'MANIFEST.json')
  if ($vm) {
    $UpdEdition = Get-UpdEdition $vm
    $UpdVariant = "$($vm.variant)"
    $UpdSuffix = Get-UpdSuffix $vm
  }
}
if ($StableFullMigration -and ($UpdEdition -cne 'full' -or $UpdVariant -or $UpdSuffix -cne '-full')) {
  throw '-StableFullMigration requires a Full installation without a variant'
}
if (($Notice -or $StartRefresh -or $Refresh) -and $PackageDir -and
    (-not $vm -or (Test-UpdIdentity $vm))) { exit 0 }
if ($Refresh) { try { Invoke-UpdRefresh } catch { }; exit 0 }
if (-not $PackageDir) { throw 'update.ps1 is run by serve.ps1 (-Update)' }
if ($Notice -or $StartRefresh) {
  try { Invoke-UpdNotice (Get-UpdLayout $PackageDir) } catch { }
  exit 0
}
if ($newModes.Count -eq 1) {
  try {
    $L = Get-UpdLayout $PackageDir
    if ($Inspect) { $code = Invoke-UpdInspect $L; exit $code }
    if ($Verify) { $code = Invoke-UpdVerify $L; exit $code }
    Invoke-UpdRepair $L
    exit 0
  } catch {
    [Console]::OutputEncoding = $Utf8
    [Console]::Out.WriteLine(([ordered]@{ ok = $false; status = 'failed'; error = "$($_.Exception.Message)";
                                          problems = @("$($_.Exception.Message)") } | ConvertTo-Json -Depth 6 -Compress))
    exit 1
  }
}
try {
  Invoke-UpdUpdate (Get-UpdLayout $PackageDir)
} catch {
  Write-Host "update: $($_.Exception.Message)"
  exit 1
}
exit 0
