#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: serve.ps1 -Update, the launch notice and its once-a-day check. serve.ps1 runs this
  script; it is not meant to be run by hand.

.DESCRIPTION
    serve.ps1 -Update                    the newest release on your channel (stable by default)
    serve.ps1 -Update -Prerelease        pre-releases too, this once
    serve.ps1 -Update -Channel prerelease   save the channel in user\settings.json, then update
    serve.ps1 -Update -WhatIf            say what an update would do; change nothing
    serve.ps1 -Update -Rollback          switch back to the previous version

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

  THE NOTICE (-Notice; serve.ps1 at each start): one line, from the cache
  %LOCALAPPDATA%\Brilliance\update-check.json, when a newer release is on your channel. -StartRefresh
  (serve.ps1, just before a foreground start) refreshes a cache older than a day in a runspace of
  this process, with a 5 s limit; the launch never waits for it, and a failure is recorded and
  silent. BRILLIANCE_NO_UPDATE_CHECK=1 or "update_check": false in user\settings.json turns both
  off. Nothing is ever downloaded unasked.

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
  [switch]$DashboardStatus,
  [switch]$DashboardCheck,
  [switch]$DashboardFinish,
  [string]$ExpectedUpdate = ''
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$UpdRepo = 'adamczhang/Brilliance'
$UpdApi = "https://api.github.com/repos/$UpdRepo/releases?per_page=30"
$UpdAgent = 'Brilliance-updater'
$UpdRootLinks = @('bin', 'tools', 'libexec', 'share', 'docs')
$UpdFrontDoors = @('Brilliance Desktop.exe', 'Brilliance Server.cmd')
$UpdDesktopFiles = @($UpdFrontDoors + 'bin\BrillianceDashboard.exe', 'bin\WebView2Loader.dll',
                     'tools\dashboard.ps1', 'dashboard\dashboard.py', 'runtime\python\python.exe',
                     'tools\goose\goose-acp.exe', 'README.txt',
                     'docs\AGENT-INSTRUCTIONS.md', 'docs\SERVER.md')
$UpdSchedulerFiles = @('dashboard/goose_runtime_contract.py', 'dashboard/goose_scheduler_runtime.py', 'dashboard/goose_scheduler_relay.py',
                       'tools/goose/goose.exe', 'tools/goose/LICENSE.txt', 'tools/goose/msvcp140.dll',
                       'tools/goose/vcruntime140.dll', 'tools/goose/vcruntime140_1.dll')
$Utf8 = New-Object Text.UTF8Encoding($false)
$RP = [IO.FileAttributes]::ReparsePoint
$DirA = [IO.FileAttributes]::Directory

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
# The newest release on the channel that has a package: its version, the ZIP and the .sha256.
function Select-UpdRelease($rels, [bool]$pre) {
  $best = $null
  foreach ($r in $rels) {
    if ($r.draft) { continue }
    if ($r.prerelease -and -not $pre) { continue }
    $v = ConvertTo-UpdVersion "$($r.tag_name)"
    if (-not $v) { continue }
    # A variant package takes only its own asset; the normal one, only the plain name.
    $suffix = $(if ($UpdVariant) { '-' + [regex]::Escape($UpdVariant) } else { '' })
    $rx = '^Brilliance-' + [regex]::Escape($v.Text) + '-[0-9a-f]{7,40}-win64' + $suffix + '\.zip$'
    $zip = @($r.assets | Where-Object { "$($_.name)" -match $rx }) | Select-Object -First 1
    if (-not $zip) { continue }
    $sha = @($r.assets | Where-Object { "$($_.name)" -eq "$($zip.name).sha256" }) | Select-Object -First 1
    if (-not $best -or (Compare-UpdVersion $v $best.Version) -gt 0) {
      $best = [pscustomobject]@{ Version = $v; Release = $r; Zip = $zip; Sha = $sha; Pre = [bool]$r.prerelease }
    }
  }
  return $best
}

# ============================================================================== the notice
function Get-UpdCachePath {
  if (-not $env:LOCALAPPDATA) { return $null }
  $leaf = $(if ($UpdVariant) { "update-check-$UpdVariant.json" } else { 'update-check.json' })
  return (Join-Path $env:LOCALAPPDATA "Brilliance\$leaf")
}
function Get-UpdOffer($b, [string]$channel) {
  if (-not $b) { return $null }
  # Bind confirmation to the selected assets, including replacements with the same display name.
  $fields = @($channel, $b.Version.Text, $b.Zip.name, $b.Zip.size, $b.Zip.id, $b.Zip.updated_at,
              $b.Zip.digest, $b.Zip.browser_download_url, $b.Sha.name, $b.Sha.id, $b.Sha.updated_at,
              $b.Sha.digest, $b.Sha.browser_download_url)
  $hash = [Security.Cryptography.SHA256]::Create()
  try {
    $proof = [BitConverter]::ToString($hash.ComputeHash($Utf8.GetBytes((ConvertTo-Json -InputObject $fields -Compress)))).Replace('-', '').ToLowerInvariant()
  } finally { $hash.Dispose() }
  return [ordered]@{
    version = $b.Version.Text; prerelease = $b.Pre; url = "$($b.Release.html_url)"
    asset = "$($b.Zip.name)"; size = [int64]$b.Zip.size; checksum = [bool]$b.Sha; confirmation = $proof
  }
}
function Invoke-UpdRefresh([int]$timeout = 5, [switch]$ReturnCache) {
  $cp = Get-UpdCachePath
  $old = Read-UpdJson $cp
  $c = [ordered]@{ checked = (Get-UpdNow); attempted = (Get-UpdNow); ok = $false; error = ''
                   stable = $(if ($old) { $old.stable } else { $null }); prerelease = $(if ($old) { $old.prerelease } else { $null }) }
  try {
    $rels = Get-UpdReleases $timeout
    foreach ($ch in 'stable', 'prerelease') {
      $b = Select-UpdRelease $rels ($ch -eq 'prerelease')
      $c[$ch] = Get-UpdOffer $b $ch
    }
    $c.ok = $true
  } catch { $c.error = "$($_.Exception.Message)" }
  if ($cp) {
    [void][IO.Directory]::CreateDirectory((Split-Path -Parent $cp))
    Write-UpdJson $cp $c
  }
  if ($ReturnCache) { return [pscustomobject]$c }
}
function Get-UpdDashboard($L) {
  $ch = Get-UpdChannel $L
  $auto = (Test-UpdCheckOn $L) -and $L.Kind -ne 'source'
  $cur = Get-UpdInstalledVersion $L.Version
  $out = [ordered]@{ kind = $L.Kind; current = $L.Version; channel = $ch; automatic = $auto
                     outcome = 'unchecked'; candidate = $null; stale = $false; error = ''; checked = 0 }
  if ($L.Kind -eq 'source' -or -not $cur) { $out.outcome = 'unavailable'; return $out }
  $cache = if ($DashboardCheck) { Invoke-UpdRefresh -Timeout 7 -ReturnCache }
           else { Read-UpdJson (Get-UpdCachePath) }
  if ($cache) {
    $offer = $cache.$ch
    $out.checked = $cache.checked
    $v = if ($offer) { ConvertTo-UpdVersion "$($offer.version)" } else { $null }
    if ($v -and (Compare-UpdVersion $v $cur) -gt 0) { $out.candidate = $offer }
    if ($cache.error -or -not $cache.ok) {
      $out.outcome = if ($cache.error) { 'offline' } else { 'unchecked' }
      $out.stale = [bool]$out.candidate
      $out.error = "$($cache.error)"
    } elseif (-not $out.candidate) {
      $out.outcome = 'current'
    } elseif (-not $offer.PSObject.Properties['checksum'] -and -not ($offer -is [Collections.IDictionary])) {
      $out.outcome = 'unchecked' # The older terminal notice did not cache asset details.
    } else {
      $out.outcome = if ($offer.checksum) { 'available' } else { 'missing-checksum' }
    }
  }
  return $out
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
    if ($nv -and (Compare-UpdVersion $nv $cur) -gt 0) {
      $how = $(if ($L.Kind -eq 'scoop') { 'scoop update brilliance' } else { 'serve.ps1 -Update' })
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
  # A runspace of this process runs this script's -Refresh: no other process, no window, and the
  # launch goes on at once. It ends with the process if the server stops first.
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
  if ("$($man.brilliance)" -ne $ver) { $bad.Add("MANIFEST.json says version '$($man.brilliance)', the release is $ver") }
  # Earlier and CPU-only packages have no BRT. A declared or present private
  # supervisor must use the integrated layout, including on rollback.
  $rt = $man.brilliance_runtime
  if ($man.PSObject.Properties['brilliance_runtime'] -or (Test-Path -LiteralPath (Join-Path $dir 'runtime\brt')) -or
      @($man.files.PSObject.Properties.Name -like 'runtime/brt/*').Count) {
    if ($rt.schema -ne 2 -or $rt.mode -ne 'integrated' -or $rt.device -ne 'brt-hip' -or
        $rt.supervisor -ne 'runtime/brt/radiance.exe' -or $rt.rank -ne 'bin/radiance.exe' -or
        -not $man.source_commit -or $rt.source_commit -ne $man.source_commit -or
        $man.files.'runtime/brt/radiance.exe' -eq $man.files.'bin/radiance.exe') {
      $bad.Add('invalid Brilliance Runtime identity')
    }
    $required = @('runtime/brt/radiance.exe', 'bin/radiance.exe', 'dashboard/model_plugins.py',
                  'libexec/brilliance/native-local.yaml')
    foreach ($name in @($man.files.PSObject.Properties.Name -like 'bin/*.dll')) {
      $dll = $name.Substring(4)
      if ($dll -in 'WebView2Loader.dll','amdhip64_7.dll','amd_comgr.dll','rocm_kpack.dll') { continue }
      if ($man.files."runtime/brt/$dll" -ne $man.files.$name) { $bad.Add("runtime dependency mismatch for $dll") }
    }
    foreach ($rel in $required) {
      if (-not $man.files.$rel) { $bad.Add("$rel is not in MANIFEST.json") }
    }
  }
  $packageVersion = ConvertTo-UpdVersion $ver
  if ($packageVersion -and (Compare-UpdVersion $packageVersion (ConvertTo-UpdVersion '0.4.3-0')) -ge 0) {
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
function Assert-UpdNoServer([string]$root) {
  $s = Get-UpdServers $root
  if ($s.Busy.Count) {
    $list = ($s.Busy | ForEach-Object { "$($_.What) (pid $($_.Id), $($_.Path))" }) -join '; '
    throw "a Brilliance server from this install is running: $list. Stop it first (Ctrl-C in its window, or tools\stop-server.ps1 -ProcessId <pid>; a service with serve.ps1 -Uninstall or sc stop), then run -Update again. Nothing was changed, and nothing is ever ended for you."
  }
  if ($s.Unknown.Count) {
    $ids = ($s.Unknown | ForEach-Object { $_.Id }) -join ', '
    throw "radiance.exe is running (pid $ids) and its path cannot be read from this PowerShell, so it may be from this install. Stop it, or run -Update from an elevated PowerShell so its path can be read. Nothing was changed."
  }
}

# ============================================================================== the switch
function Get-UpdState([string]$root) {
  $s = Read-UpdJson (Join-Path $root 'update-state.json')
  if (-not $s) { return [pscustomobject]@{ active = ''; previous = ''; cleanup = '' } }
  foreach ($k in 'active', 'previous', 'cleanup') { if (-not $s.PSObject.Properties[$k]) { $s | Add-Member -NotePropertyName $k -NotePropertyValue '' } }
  return $s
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
      'Double-click Brilliance Desktop.exe for the desktop sandbox.'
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
    $target = Join-Path $root $name
    $source = Join-Path $package $name
    if ((Test-Path -LiteralPath $source -PathType Leaf) -and $null -eq (Get-UpdAttr $target)) {
      # Publish only complete files. Once installed, both launchers follow the active version.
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
  $skip = @('versions', 'user', 'current', 'current.new', 'current.old', '.update-tmp', '.update.lock', 'update-state.json')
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
  # The flat Dashboard host and Python still have DLLs mapped. Clean the flat copy from the
  # verified new Dashboard once it has reopened, using the same interrupted-cleanup marker.
  if (-not $ExpectedUpdate) {
    Invoke-UpdCleanup $root $oldVer
    Save-UpdState $root $newVer $oldVer ''
  }
  $other = @($added | Where-Object { $mine -notcontains $_ })
  if ($other.Count) { Write-Host "update: left where they are (yours): $(($other | Select-Object -First 10) -join ', ')$(if ($other.Count -gt 10) { ', ...' })" }
}

# ============================================================================== -Update
function Invoke-UpdUpdate($L) {
  switch ($L.Kind) {
    'source' { throw 'this is a source checkout, not a package: update it with git and win\build.ps1' }
    'scoop' { throw 'Scoop installed this copy: update it with "scoop update brilliance"' }
  }
  $cur = Get-UpdInstalledVersion $L.Version
  if (-not $cur) { throw "this package's MANIFEST.json gives no release version ('$($L.Version)'): -Update updates a released package" }
  $root = $L.Root
  if (($env:BRILLIANCE_UPDATE_API -or $env:BRILLIANCE_UPDATE_TEST_PROCS) -and (Test-UpdElevated)) {
    Write-Host "update: elevated: BRILLIANCE_UPDATE_API and BRILLIANCE_UPDATE_TEST_PROCS are for tests and ignored here; releases come from $UpdApi"
  }
  if ($Channel) {
    if ($Channel -notin 'stable', 'prerelease') { throw "-Channel takes stable or prerelease, not '$Channel'" }
    if (-not $WhatIf) { Set-UpdChannel $L $Channel; Write-Host "update: channel $Channel saved in $(Join-Path $L.UserDir 'settings.json')" }
  }
  $chan = $(if ($Channel) { $Channel } else { Get-UpdChannel $L })
  $pre = $Prerelease -or $chan -eq 'prerelease'
  if ($WhatIf) {
    $s = Get-UpdServers $root
    if ($s.Busy.Count -or $s.Unknown.Count) { Write-Host 'update: -WhatIf: a radiance.exe that may be from this install is running; a real -Update would refuse until it stops' }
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
    if ($ExpectedUpdate) {
      $offer = Get-UpdOffer $b $chan
      if (-not $offer -or $offer.confirmation -cne $ExpectedUpdate -or
          (Compare-UpdVersion $b.Version $cur) -le 0) {
        Write-Host 'update: the checked offer changed; check again and confirm the new offer'
        exit 3
      }
    }
    $what = $(if ($pre) { 'stable and pre-release' } else { 'stable' })
    if (-not $b -or (Compare-UpdVersion $b.Version $cur) -le 0) {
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
      if ($first) { Write-Host "     (first update) copy this version to versions\$($cur.Text), your profiles to user\profiles, then replace serve.ps1 and delete the package files you did not change" }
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
    $zipPath = Join-Path $tmp "$($b.Zip.name)"
    $shaPath = "$zipPath.sha256"
    Invoke-UpdGet "$($b.Sha.browser_download_url)" $shaPath 30
    $line = [IO.File]::ReadAllText($shaPath)
    if ($line -notmatch '^\s*([0-9A-Fa-f]{64})(?:\s+\*?(\S+))?') { throw "$($b.Zip.name).sha256 holds no SHA-256; refused" }
    $want = $Matches[1].ToLowerInvariant()
    if ($Matches[2] -and $Matches[2] -ne "$($b.Zip.name)") { throw "$($b.Zip.name).sha256 names another file ($($Matches[2])); refused" }
    Write-Host "update: downloading $($b.Zip.name)"
    Invoke-UpdGet "$($b.Zip.browser_download_url)" $zipPath 60
    $got = Get-UpdSha $zipPath
    if ($got -ne $want) { Remove-UpdTree $tmp; throw "the download's SHA-256 is $got, and the release's .sha256 says $want; refused, nothing was changed" }
    $hasDigest = $b.Zip.PSObject.Properties['digest'] -and "$($b.Zip.digest)" -match '^sha256:([0-9a-f]{64})$'
    if (-not $hasDigest -and (Test-UpdElevated)) {
      Remove-UpdTree $tmp; throw "elevated updates require GitHub's SHA-256 asset digest; refused, nothing was changed"
    }
    if ($hasDigest -and "$($b.Zip.digest)" -ne "sha256:$got") {
      Remove-UpdTree $tmp; throw "the download's SHA-256 is $got, and GitHub's digest for the asset is $($Matches[1]); refused, nothing was changed"
    }
    Write-Host "update: SHA-256 checked ($got)"
    $newDir = Join-Path $tmp "pkg-$v"
    Expand-UpdZip $zipPath $newDir
    [IO.File]::Delete($zipPath)
    $bad = @(Test-UpdPackage $newDir $v -Hashes)
    $newMan = Read-UpdJson (Join-Path $newDir 'MANIFEST.json')
    $newVariant = $(if ($newMan -and $newMan.PSObject.Properties['variant']) { "$($newMan.variant)" } else { '' })
    if ($newVariant -ne $UpdVariant) {
      $bad += "it is the $(if ($newVariant) { $newVariant } else { 'normal' }) package and this install is the $(if ($UpdVariant) { $UpdVariant } else { 'normal' }) one"
    }
    if ($ExpectedUpdate) {
      $bad += @($UpdDesktopFiles | Where-Object { -not (Test-Path -LiteralPath (Join-Path $newDir $_) -PathType Leaf) } |
                ForEach-Object { "desktop file $_ is missing" })
    }
    if ($bad.Count) { Remove-UpdTree $tmp; throw "the package does not hold together ($($bad -join '; ')); refused, nothing was changed" }
    Write-Host "update: unpacked and checked against its MANIFEST.json"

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

# ============================================================================== main
# This package's variant (MANIFEST.json "variant"; '' for the normal package): which release asset it
# updates from and which check cache it keeps. A name that is not lower-case words and hyphens is
# not trusted: such a package is offered no update.
$UpdVariant = ''
if ($PackageDir) {
  $vm = Read-UpdJson (Join-Path $PackageDir 'MANIFEST.json')
  if ($vm -and $vm.PSObject.Properties['variant'] -and "$($vm.variant)") {
    $UpdVariant = "$($vm.variant)"
    if ($UpdVariant -notmatch '^[a-z0-9]+(-[a-z0-9]+)*$') { $UpdVariant = 'invalid-variant' }
  }
}
if ($Refresh) { try { Invoke-UpdRefresh } catch { }; exit 0 }
if (-not $PackageDir) { throw 'update.ps1 is run by serve.ps1 (-Update)' }
if ($DashboardStatus -or $DashboardCheck) {
  [Console]::OutputEncoding = $Utf8
  Get-UpdDashboard (Get-UpdLayout $PackageDir) | ConvertTo-Json -Depth 6 -Compress
  exit 0
}
if ($DashboardFinish) {
  $L = Get-UpdLayout $PackageDir
  if ($L.Kind -eq 'versioned') {
    $st = Get-UpdState $L.Root
    $needsLinks = (Test-Path -LiteralPath (Join-Path $L.Package 'README.txt')) -and
                  (($null -eq (Get-UpdAttr (Join-Path $L.Root 'README.txt'))) -or
                   ($null -eq (Get-UpdAttr (Join-Path $L.Root 'docs'))))
    $needsFrontDoors = @($UpdFrontDoors | Where-Object {
      (Test-Path -LiteralPath (Join-Path $L.Package $_) -PathType Leaf) -and
      $null -eq (Get-UpdAttr (Join-Path $L.Root $_))
    }).Count -gt 0
    if (($st.cleanup -or $needsLinks -or $needsFrontDoors) -and $st.active -eq $L.Version) {
      $path = Join-Path $L.Root '.update.lock'
      $lock = [IO.File]::Open($path, [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
      try {
        $st = Get-UpdState $L.Root
        if ($st.cleanup -and $st.active -eq $L.Version) {
          Invoke-UpdCleanup $L.Root $st.cleanup
          Save-UpdState $L.Root $st.active $st.previous ''
        } elseif ($st.active -eq $L.Version) {
          Set-UpdRootLinks $L.Root
        }
      } finally { $lock.Dispose(); Remove-Item -LiteralPath $path -Force -ErrorAction SilentlyContinue }
    }
  }
  exit 0
}
if ($Notice -or $StartRefresh) {
  try { Invoke-UpdNotice (Get-UpdLayout $PackageDir) } catch { }
  exit 0
}
try {
  Invoke-UpdUpdate (Get-UpdLayout $PackageDir)
} catch {
  Write-Host "update: $($_.Exception.Message)"
  exit 1
}
exit 0
