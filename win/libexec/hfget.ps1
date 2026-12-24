#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: fetch a Hugging Face repo with the curl.exe Windows ships and nothing else.

.DESCRIPTION
  The Windows twin of scripts/hfget.sh, step for step and exit code for exit code, so
  `radiance --model <org/repo>` behaves the same on both platforms (core/hf_model.cpp runs it):

    hfget.ps1 <repo-id> [dest-dir] [revision] [file] [-Plan]

  WHAT IT WILL DO COMES FIRST: before any transfer it prints the repo, the revision with the commit
  the hub resolves it to (the listing and every file are then read at that commit, so they agree),
  the destination, and each file with its exact size in bytes and what is done with it (fetched,
  resumed, kept), then the bytes still to fetch against the free space. -Plan stops there: nothing
  is created, changed or transferred (serve.ps1 -Fetch -WhatIf shows it so).

  A REPO OF SEVERAL CONTAINERS NEEDS A CHOICE: with no [file], a listing that holds more than one
  top-level .rad (a ladder of sizes of one model) is refused before anything is fetched, with each
  container's name and size and the line that fetches one (exit 4). radiance serves one container,
  and would refuse the directory after a download of every size.

  Without [dest-dir]: <store>\<owner>\<repo>, the store radiance's own fetch of a repo id uses:
  BRILLIANCE_HF_CACHE, else %XDG_CACHE_HOME%\radiance\hf, else %LOCALAPPDATA%\radiance\hf.

  ONE FILE OF A REPO: with [file], only that file is fetched. A repo that holds a whole ladder of
  containers (sixteen sizes of one model, 170 GiB) is not what a profile serving one of them wants.
  Its manifest and ledger carry the file's name (.hfget-manifest-<file>), so they never claim the
  directory is a copy of the repo.

  Set HF_TOKEN for a gated or private repo. curl reads it from a config on its stdin, never from its
  command line, which other processes and process-creation auditing can read.

  Re-running resumes: a file whose local size matches the listing is skipped, and a short one of the
  version being fetched is continued with `curl -C -` and, once whole, checked against its LFS sha256.
  Within a run, a transfer that fails is tried again up to five times, 5 s apart, each try a new
  curl that resumes at the partial file's length (curl's own --retry asked for byte 0 again).

  A CHANGED FILE IS FETCHED AGAIN WHOLE, at any size: a complete run records each file's content key
  (the LFS sha256, or the size for a small file) in <dest>\.hfget-manifest, written only when every
  file arrived and withdrawn before a run changes anything, so its presence means the directory is a
  complete copy of some revision. A run that stops part way leaves <dest>\.hfget-partial instead:
  the key of every file it started and of every file it knows to be whole, so the next run resumes a
  partial file only into the version it began, and hashes again only what nothing vouches for.

  WEIGHT DUPLICATES ARE SKIPPED: when the listing holds any .safetensors, the other weight formats
  (.bin .msgpack .h5 .onnx .onnx_data .gguf .rad) are left behind. A .pth is a duplicate only when it is
  the model's own weights again (pytorch_model*.pth, consolidated*.pth); any other is a part the
  safetensors do not hold (a codec, say) and is fetched, as upstream's hfget.sh does.

  A LISTED NAME THAT WOULD LAND OUTSIDE THE DESTINATION -- absolute, carrying a .. segment, holding
  a control character, a '#' or a '?' (where curl would end the path and fetch another object), a
  double quote, or naming hfget's own manifest -- refuses the whole listing (exit 1), as
  hfget.sh does: skipping it would leave a directory that reads as complete and is not.

  EVERY LFS FILE IS HASHED once it has arrived and compared with the sha256 the listing claims; a
  mismatch deletes it and fails the run, so the hub cannot hand back one file for another at the
  same size, and a resumed transfer cannot splice into a plausible length.

  A SPLIT CONTAINER (Brilliance, 2026-12-06): the Hub takes files up to 50 GB, so a large container
  ships as <name>.rad.part-00, -01, ... with a SHA256SUMS beside them that covers each part and the
  joined file. The set counts as the one container <name>.rad: [file] may name it, and a repo of one
  such set is fetched whole. Each part is fetched (resumable, LFS-checked as any file) and its
  sha256 compared with SHA256SUMS; the parts are joined in order into <name>.rad, whose sha256 must
  match SHA256SUMS' line for it; then the parts are deleted (-KeepParts keeps them). The verified
  join is recorded in <dest>\.hfget-joined-<name>.rad, so a later run keeps the joined file instead
  of fetching the deleted parts again. A part set without a SHA256SUMS, or with a gap in its
  numbering, refuses the listing (exit 1). The joined copy needs its size in free space beside the
  parts, which the plan counts.

  Adapted from Brilliance 0.2.2's scripts/hfget.ps1 to radiance 2.1's hfget.sh.

  Exit status: 0 complete (with -Plan: the plan was printed); 3 nothing on disk was changed (the
  listing could not be read, what is still to fetch does not fit, or a file to be replaced is open
  in another process), so a complete earlier copy is intact; 4 the repo holds several containers
  and no [file] chose one, nothing changed; anything else, a transfer failed and a file may be
  partial -- re-run to resume.

  A RENAMED REPOSITORY IS ONE MODEL UNDER BOTH NAMES (Brilliance, 2026-12-20). repo-aliases.json beside
  this script lists repositories their owners renamed (old name, current name). Either name fetches the
  current one. When [dest-dir] is the usual <store>\<owner>\<repo> of either name, the folders of both
  names are looked at after the listing: a copy held under the current name, or a download already
  started there, stays there; else a copy under an old name (every LFS file at its listed size, its
  record, if any, at the listed key, and a file with no record checked against its sha256 before a real
  run uses it) is used in place, nothing moved or renamed; else the download goes to the current name's
  folder. One line says which. -ResolvedTo FILE writes the folder used (serve.ps1 and
  core\hf_model.cpp read it); before the listing, it names the folder holding a complete copy, so a hub
  that cannot be asked (exit 3) still finds one under the old name. BRILLIANCE_REPO_ALIASES_TEST
  (win\tests only) names another map.

  HFGET_JOBS concurrent transfers, default 4, 1 to 16. HF_ENDPOINT replaces https://huggingface.co
  (a mirror, or a local stand-in for tests).

  Windows PowerShell 5.1 compatible; ASCII only.
#>
param(
  [Parameter(Position = 0)][string]$Repo,
  [Parameter(Position = 1)][string]$Dest,
  [Parameter(Position = 2)][string]$Rev = 'main',
  [Parameter(Position = 3)][string]$Only = '',
  [switch]$Plan,
  [switch]$PlanJson,
  [switch]$KeepParts,
  [string]$ResolvedTo = ''
)

$ErrorActionPreference = 'Continue'
# Any error this script did not expect ends it as a failed transfer: the manifest is never written
# past one, so a complete-looking directory is never left behind by a broken run. The transfers in
# flight end with it rather than go on writing behind a run that has already reported failure.
trap {
  [Console]::Error.WriteLine("hfget: $($_.Exception.Message)")
  foreach ($j in @($running)) { if ($j) { try { $j.Proc.Kill() } catch { } } }
  if ($manTmp -and (Test-Path -LiteralPath $manTmp)) { Remove-Item -LiteralPath $manTmp -Force }
  exit 1
}
$ProgressPreference = 'SilentlyContinue'   # the progress bar makes Invoke-WebRequest crawl
# The Desktop review needs metadata only. Skip all cache planning and transfer state in this mode.
$downloadState = if (-not $PlanJson) { $env:BRILLIANCE_FETCH_STATE }
$downloadGate = if (-not $PlanJson) { $env:BRILLIANCE_FETCH_GATE }
$downloadClock = [Diagnostics.Stopwatch]::StartNew()
$downloaded = [int64]0
$downloadTotal = [int64]0
$publishedAt = 0.0
$publishedPhase = ''

function Publish-DownloadState([string]$phase) {
  if (-not $downloadState) { return }
  $elapsed = $downloadClock.Elapsed.TotalSeconds
  if ($phase -eq $script:publishedPhase -and $elapsed - $script:publishedAt -lt 0.4) { return }
  $script:publishedAt = $elapsed
  $script:publishedPhase = $phase
  $bytes = $script:downloaded
  foreach ($job in $running) {
    if (-not $job) { continue }
    $file = Get-Item -LiteralPath $job.Local -ErrorAction SilentlyContinue
    if ($file) { $bytes += [Math]::Max([int64]0, [Math]::Min($file.Length, $job.Entry.Size) - $job.StartAt) }
  }
  $rate = if ($elapsed -ge 1 -and $bytes -gt 0) { [int64]($bytes / $elapsed) } else { 0 }
  $eta = if ($rate -gt 0) { [int64][Math]::Ceiling([Math]::Max(0, $downloadTotal - $bytes) / $rate) } else { $null }
  $state = @{ repository = $Repo; phase = $phase; bytes = $bytes; total = $downloadTotal; rate = $rate; eta = $eta }
  $tmp = "$downloadState.tmp-$PID"
  try {
    [IO.File]::WriteAllText($tmp, ($state | ConvertTo-Json -Compress), (New-Object Text.UTF8Encoding($false)))
    if ([IO.File]::Exists($downloadState)) { [IO.File]::Replace($tmp, $downloadState, [NullString]::Value) }
    else { [IO.File]::Move($tmp, $downloadState) }
  } catch {
    # A transient status-file failure must not interrupt a model transfer.
    try { [IO.File]::Delete($tmp) } catch { }
  }
}

function Assert-DownloadContinues {
  if (-not $downloadGate -or -not [IO.File]::Exists($downloadGate)) { return }
  # Only the curl handles created by this invocation. The ledger already records
  # the revision of each partial file, so the next run can resume those files.
  foreach ($job in $running) {
    if ($job -and $job.Proc -and -not $job.Proc.HasExited) {
      try { $job.Proc.Kill() } catch { }
      if (-not $job.Proc.WaitForExit(5000)) {
        [Console]::Error.WriteLine('hfget: a transfer did not stop after cancellation')
        exit 1
      }
    }
  }
  if ($manTmp) { Remove-Item -LiteralPath $manTmp -Force -ErrorAction SilentlyContinue }
  Publish-DownloadState 'cancelled'
  [Console]::Error.WriteLine('hfget: download cancelled; re-run to resume')
  exit 130
}

if ($downloadGate) { Assert-DownloadContinues }
if ($downloadState) { Publish-DownloadState 'preparing' }
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

if (-not $Repo) { [Console]::Error.WriteLine('usage: hfget.ps1 <repo-id> [dest-dir] [revision] [file] [-Plan]'); exit 2 }
# RENAMED REPOSITORIES (repo-aliases.json, above): an old name is fetched as the current one, and the old
# names' folders in the same store are where an earlier copy may be.
$aliasMap = if ($env:BRILLIANCE_REPO_ALIASES_TEST) { $env:BRILLIANCE_REPO_ALIASES_TEST } else { Join-Path $PSScriptRoot 'repo-aliases.json' }
$aliasEntries = @()
if (Test-Path -LiteralPath $aliasMap -PathType Leaf) {
  try { $aliasEntries = @((ConvertFrom-Json -InputObject ([IO.File]::ReadAllText($aliasMap))).renamed | Where-Object { $_ -and $_.from -and $_.to }) }
  catch { [Console]::Error.WriteLine("hfget: $aliasMap could not be read ($($_.Exception.Message)); renamed repositories are not recognized"); $aliasEntries = @() }
}
foreach ($a in $aliasEntries) {
  if ([string]$a.from -ieq $Repo) {
    Write-Output "hfget: $Repo was renamed $($a.to) on the hub ($([IO.Path]::GetFileName($aliasMap))); fetching it as $($a.to)"
    $Repo = [string]$a.to
    break
  }
}
$aliasFrom = @($aliasEntries | Where-Object { [string]$_.to -ieq $Repo } | ForEach-Object { [string]$_.from })
# The names go into a URL and a path, so both are held to the hub's own characters (hfget.sh's rule).
# -cnotmatch on \A..\z: '$' would let a trailing newline by.
if ($Repo -cnotmatch '\A[A-Za-z0-9._-]+/[A-Za-z0-9._-]+\z' -or $Repo.Contains('..')) {
  [Console]::Error.WriteLine("hfget: invalid repo-id '$Repo' (owner/name is expected)"); exit 2
}
if ($Rev -cnotmatch '\A[A-Za-z0-9._/-]+\z' -or $Rev -match '^/|/\z' -or $Rev -eq '.' -or $Rev.Contains('..')) {
  [Console]::Error.WriteLine("hfget: invalid revision '$Rev'"); exit 2
}
if (-not $Dest) {
  # radiance's own store for a repo id (core\hf_model.cpp, hf_default_download_dir), so a file
  # fetched here and a profile naming the repo find the same copy.
  $store = $env:BRILLIANCE_HF_CACHE
  if (-not $store -and $env:XDG_CACHE_HOME) { $store = Join-Path $env:XDG_CACHE_HOME 'radiance\hf' }
  if (-not $store -and $env:LOCALAPPDATA) { $store = Join-Path $env:LOCALAPPDATA 'radiance\hf' }
  if (-not $store) { [Console]::Error.WriteLine('hfget: no destination given, and neither BRILLIANCE_HF_CACHE nor LOCALAPPDATA names a store'); exit 2 }
  $Dest = Join-Path $store ($Repo -replace '/', '\')
}
# A destination that is <store>\<owner>\<repo> of either name becomes the current name's folder, and the
# old names' folders beside it are candidates (decided after the listing). Any other destination is the
# caller's own choice and is used as given.
$aliasDirs = @()
$recMark = if ($Only) { '-' + ($Only -replace '[\\/]', '_') } else { '' }
if ($aliasFrom.Count) {
  $full = ($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Dest) -replace '/', '\').TrimEnd('\')
  foreach ($n in @(@($Repo) + $aliasFrom)) {
    $tail = '\' + ($n -replace '/', '\')
    if ($full.EndsWith($tail, [StringComparison]::OrdinalIgnoreCase)) {
      $storeRoot = $full.Substring(0, $full.Length - $tail.Length)
      $Dest = Join-Path $storeRoot ($Repo -replace '/', '\')
      $aliasDirs = @($aliasFrom | ForEach-Object { Join-Path $storeRoot ($_ -replace '/', '\') })
      break
    }
  }
}
function Write-Resolved([string]$dir) {
  if (-not $ResolvedTo) { return }
  $dir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($dir)
  try { [IO.File]::WriteAllText($ResolvedTo, $dir, (New-Object Text.UTF8Encoding($false))) } catch { }
}
# Until the listing decides: the folder holding a complete copy (hfget's manifest), the current name's first.
$held = $null
if ($aliasDirs.Count -and -not (Test-Path -LiteralPath (Join-Path $Dest ".hfget-manifest$recMark") -PathType Leaf)) {
  $held = @($aliasDirs | Where-Object { Test-Path -LiteralPath (Join-Path $_ ".hfget-manifest$recMark") -PathType Leaf }) | Select-Object -First 1
}
Write-Resolved $(if ($held) { $held } else { $Dest })
# 0 would never start a transfer; past a few streams the link is saturated and the disk only seeks.
$jobs = 4
if ($env:HFGET_JOBS -match '^\d+$') { $jobs = [int][Math]::Max(1, [Math]::Min(16, [double]$env:HFGET_JOBS)) }
$curl = Join-Path $env:SystemRoot 'System32\curl.exe'
if (-not (Test-Path -LiteralPath $curl)) { [Console]::Error.WriteLine('hfget: curl.exe is required (Windows 10 1803 or later ships it)'); exit 2 }

$hub = 'https://huggingface.co'
if ($env:HF_ENDPOINT) { $hub = $env:HF_ENDPOINT.TrimEnd('/') }
# A quote, a backslash or a control character in the token would end the curl config line and start
# another option, and no hub token holds one: refused by name, never sent altered (hfget.sh's rule).
$token = ''
if ($env:HF_TOKEN) {
  $token = $env:HF_TOKEN
  if ($token -match '["\\\x00-\x1f\x7f]') { [Console]::Error.WriteLine('hfget: HF_TOKEN contains invalid characters'); exit 2 }
}
$headers = @{}
$curlCfg = ''
if ($token) {
  $headers['Authorization'] = "Bearer $token"
  $curlCfg = 'header = "Authorization: Bearer ' + $token + '"' + "`n"
  # A UTF-8 BOM ahead of the config's first option makes curl reject it. Windows PowerShell's
  # Process.Start writes the preamble of Console.InputEncoding into a redirected stdin as it starts
  # the child (before anything can be written past it), and under code page 65001 that encoding has
  # one; the same code page without a preamble is set here, through the console's own setter.
  # PowerShell 7 is told the encoding per process (Start-Curl). powershell.exe always has a console
  # (started without one, it runs no script), so the setter has one to set; should it still fail,
  # the run stops here, before anything changes, rather than send curl a config it rejects.
  if ($PSVersionTable.PSEdition -ne 'Core' -and [Console]::InputEncoding.GetPreamble().Length -gt 0) {
    try { [Console]::InputEncoding = New-Object System.Text.UTF8Encoding($false) } catch { }
    if ([Console]::InputEncoding.GetPreamble().Length -gt 0) {
      [Console]::Error.WriteLine('hfget: HF_TOKEN is set, but the console input encoding adds a byte-order mark curl would reject and could not be changed; nothing was fetched')
      exit 3
    }
  }
}

# THE COMMIT THE REVISION NAMES, asked first, so the listing and every file are read at that one
# commit and the plan can say which it is. A hub or mirror that does not answer (or answers with
# something else) leaves the revision as given, which is how this script read it before.
$commit = ''
try {
  $revisionTimeout = if ($downloadGate) { 6 } else { 30 }
  $rv = Invoke-WebRequest -Uri "$hub/api/models/$Repo/revision/$([Uri]::EscapeDataString($Rev))" -Headers $headers -UseBasicParsing -TimeoutSec $revisionTimeout -ErrorAction Stop
  $rj = ConvertFrom-Json -InputObject $rv.Content
  if ($rj -is [System.Management.Automation.PSCustomObject] -and $rj.PSObject.Properties['sha'] -and [string]$rj.sha -match '^[0-9a-f]{40}$') { $commit = [string]$rj.sha }
} catch { $commit = '' }
if ($downloadGate) { Assert-DownloadContinues }
$at = if ($commit) { $commit } else { $Rev }
Write-Output "hfget: listing $Repo@$Rev$(if ($commit) { " (commit $commit)" })"
# THE LISTING IS PAGINATED AND THE PAGE SIZE IS SMALL: follow the Link rel="next" cursor until
# there is none, or a checkpoint arrives missing most of its shards with every size check passing.
$api = "$hub/api/models/$Repo/tree/$at`?recursive=true&expand=true"
$listing = New-Object System.Collections.Generic.List[object]
$page = 0
$listingLimits = @{}
if ($downloadGate -or $PlanJson) { $listingLimits.TimeoutSec = 6 }
while ($api) {
  if ($downloadGate) { Assert-DownloadContinues }
  try {
    $resp = Invoke-WebRequest -Uri $api -Headers $headers -UseBasicParsing -ErrorAction Stop @listingLimits
  } catch {
    if ($downloadGate) { Assert-DownloadContinues }
    [Console]::Error.WriteLine("hfget: listing $Repo@$Rev failed: $($_.Exception.Message)")
    [Console]::Error.WriteLine('hfget: a gated or private repo needs HF_TOKEN in the environment')
    exit 3
  }
  if ($downloadGate) { Assert-DownloadContinues }
  # -InputObject, not the pipeline: Windows PowerShell 5.1 hands a top-level JSON array down a
  # pipeline as ONE object, and the foreach statement below enumerates it either way.
  $body = $null
  try { $body = ConvertFrom-Json -InputObject $resp.Content } catch { $body = $null }
  if ($null -eq $body) { [Console]::Error.WriteLine("hfget: listing $Repo@$Rev returned no file list"); exit 3 }
  foreach ($e in $body) {
    if (-not $e.PSObject.Properties['type'] -or -not $e.PSObject.Properties['path']) {
      [Console]::Error.WriteLine("hfget: listing $Repo@$Rev returned no file list"); exit 3
    }
    $listing.Add($e)
  }
  $api = $null
  # One string: PowerShell 7 gives each header as an array, and -match on an array filters it
  # without setting $Matches.
  $link = @($resp.Headers['Link']) -join ', '
  if ($link -match '<([^>]*)>;\s*rel="next"') { $api = $Matches[1] }
  # The token goes with every page, so the next one is asked of the hub alone (hfget.sh's rule), or of
  # the mirror HF_ENDPOINT names, whose pages may carry the hub's own links.
  if ($api -and -not ($api.StartsWith("$hub/", [StringComparison]::Ordinal) -or $api.StartsWith('https://huggingface.co/', [StringComparison]::Ordinal))) {
    [Console]::Error.WriteLine('hfget: refusing pagination Link to non-HuggingFace URL'); exit 1
  }
  $page++
  if ($page -gt 200) { [Console]::Error.WriteLine('hfget: listing did not terminate after 200 pages'); exit 1 }
}
Write-Output "hfget: $page page(s) of listing"

$files = @($listing | Where-Object { $_.type -eq 'file' })
# Names that would not land inside the destination refuse the listing (hfget.sh's rule).
$bad = @($files | Where-Object {
  $p = [string]$_.path
  $p -match '^[/\\]' -or $p -match '(^|[/\\])\.\.([/\\]|$)' -or $p -match '[\x00-\x1f\x7f]' -or
  $p -match '(^|[/\\])\.hfget-(manifest|joined|partial)' -or $p -match '^[A-Za-z]:' -or $p -match '\\' -or
  # curl ends a URL path at '#' or '?' and fetches the stripped name, a real object a listing can
  # name with its size and oid, so the bytes would land under a name nobody asked for (upstream
  # 444b851, hfget.sh's screen).
  # A double quote would end curl's quoted argument (Start-Curl) and start another; no Windows file
  # name holds one.
  $p -match '[#?"]'
} | ForEach-Object { $_.path })
if ($bad.Count -gt 0) {
  [Console]::Error.WriteLine("hfget: the listing names '$($bad -join ', ')', which does not land inside the destination")
  exit 1
}
$haveSt = @($files | Where-Object { $_.path -like '*.safetensors' }).Count
if ($haveSt -gt 0) {
  $files = @($files | Where-Object {
    -not ($_.path -match '\.(bin|msgpack|h5|onnx|onnx_data|gguf|rad)$' -or
          $_.path -match '(^|/)(pytorch_model|consolidated)[^/]*\.pth$')
  })
}
# SPLIT CONTAINERS (Brilliance): <name>.rad.part-NN pieces, numbered from 0 without a gap, with a
# SHA256SUMS in the same folder. A listing that also holds <name>.rad itself serves that, and its
# parts are ordinary files.
$splits = @{}      # <name>.rad -> its part entries in order
$splitSums = @{}   # <name>.rad -> the SHA256SUMS path beside it
foreach ($f in $files) {
  if ([string]$f.path -notmatch '^(.+\.rad)\.part-(\d+)$') { continue }
  $b = $Matches[1]
  if (@($files | Where-Object { $_.path -eq $b }).Count) { continue }
  if (-not $splits.ContainsKey($b)) { $splits[$b] = New-Object System.Collections.Generic.List[object] }
  $splits[$b].Add([pscustomobject]@{ Index = [int]$Matches[2]; File = $f })
}
foreach ($b in @($splits.Keys)) {
  $ordered = @($splits[$b] | Sort-Object Index)
  for ($i = 0; $i -lt $ordered.Count; $i++) {
    if ($ordered[$i].Index -ne $i) {
      [Console]::Error.WriteLine("hfget: $Repo@$Rev splits $b into parts with a gap or a repeat at part $i; refusing the listing")
      exit 1
    }
  }
  $splits[$b] = @($ordered | ForEach-Object { $_.File })
  $dir = if ($b -match '/') { $b.Substring(0, $b.LastIndexOf('/') + 1) } else { '' }
  $sums = "${dir}SHA256SUMS"
  if (-not @($files | Where-Object { $_.path -eq $sums }).Count) {
    [Console]::Error.WriteLine("hfget: $Repo@$Rev splits $b into $($ordered.Count) parts with no $sums beside them to check the join; refusing the listing")
    exit 1
  }
  $splitSums[$b] = $sums
}
# Several top-level containers and no file named: the choice is the operator's, made before a byte
# moves (radiance serves one, and core\hf_model.cpp refuses such a directory after the download).
# A split container counts as one, at the size of its parts.
$rads = @($files | Where-Object { $_.path -like '*.rad' -and $_.path -notmatch '/' })
foreach ($b in $splits.Keys) {
  if ($b -match '/') { continue }
  $rads += [pscustomobject]@{ path = "$b (in $(@($splits[$b]).Count) parts)"; size = [int64](@($splits[$b]) | Measure-Object size -Sum).Sum }
}
if (-not $Only -and $rads.Count -gt 1) {
  [Console]::Error.WriteLine("hfget: $Repo@$Rev holds $($rads.Count) containers; name the one to fetch (nothing was fetched):")
  foreach ($r in ($rads | Sort-Object { [int64]$_.size })) {
    [Console]::Error.WriteLine(("  {0,-48} {1,19:N0} bytes ({2:N2} GiB)" -f $r.path, [int64]$r.size, ([int64]$r.size / 1GB)))
  }
  [Console]::Error.WriteLine("  hfget.ps1 $Repo <dest-dir> $Rev <file>")
  exit 4
}
# The split containers this run joins: the one [file] names, or every one in a whole-repo fetch.
$joins = @()
if ($Only) {
  if ($splits.ContainsKey($Only)) {
    $joins = @($Only)
    $files = @(@($splits[$Only]) + @($files | Where-Object { $_.path -eq $splitSums[$Only] }))
  } else {
    $files = @($files | Where-Object { $_.path -eq $Only })
  }
  if ($files.Count -eq 0) { [Console]::Error.WriteLine("hfget: $Repo@$Rev has no file '$Only'"); exit 3 }
} else {
  $joins = @($splits.Keys | Sort-Object)
}
if ($files.Count -eq 0) { [Console]::Error.WriteLine('hfget: the listing has no files'); exit 3 }

# Content keys: the LFS sha256, or the size for a file not in LFS. Sha is the key again when it is
# a sha256 this script can check.
$entries = @(foreach ($f in $files) {
  $oid = ''
  if ($f.PSObject.Properties['lfs'] -and $f.lfs -and $f.lfs.oid) { $oid = [string]$f.lfs.oid }
  $sha = ''
  if ($oid -match '^(sha256:)?([0-9a-fA-F]{64})$') { $sha = $Matches[2].ToLowerInvariant() }
  [pscustomobject]@{ Size = [int64]$f.size; Key = $(if ($oid) { $oid } else { [string]$f.size }); Sha = $sha; Path = [string]$f.path }
})

if ($PlanJson) {
  $quotedFiles = @($entries | ForEach-Object { @{ path = $_.Path; bytes = $_.Size } })
  # Escape non-ASCII so Windows PowerShell's console code page cannot change the path.
  $metadata = ConvertTo-Json -InputObject @{ files = $quotedFiles } -Compress -Depth 4
  Write-Output ('hfget-json: ' + [regex]::Replace($metadata, '[^\x00-\x7f]', {
    param($m)
    '\u{0:x4}' -f [int][char]$m.Value[0]
  }))
  exit 0
}

# A 1 MiB read and CNG's SHA-256 rather than Get-FileHash, which takes about twice as long, and a
# shard is tens of GB. $null when the file cannot be read, which no key matches.
function Get-Sha256([string]$p) {
  $alg = $null
  try { $alg = New-Object System.Security.Cryptography.SHA256Cng } catch { $alg = [System.Security.Cryptography.SHA256]::Create() }
  try {
    $s = [System.IO.FileStream]::new($p, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::Read, 1MB, [System.IO.FileOptions]::SequentialScan)
    try {
      if ($downloadGate) {
        $buffer = New-Object byte[] (1MB)
        while (($count = $s.Read($buffer, 0, $buffer.Length)) -gt 0) {
          Assert-DownloadContinues
          [void]$alg.TransformBlock($buffer, 0, $count, $null, 0)
        }
        [void]$alg.TransformFinalBlock($buffer, 0, 0)
        $h = $alg.Hash
      } else {
        $h = $alg.ComputeHash($s)
      }
    } finally { $s.Dispose() }
    return [BitConverter]::ToString($h).Replace('-', '').ToLowerInvariant()
  } catch {
    return $null
  } finally { $alg.Dispose() }
}

# RENAMED REPOSITORIES, decided from the listing (repo-aliases.json, above). A folder holds a copy when
# every LFS file (every file when none is in LFS) is there at its listed size and any record of it (the
# manifest, or the ledger's last line) carries the listed key; a split container's verified join stands for
# its parts. The current name's folder wins when it holds a copy or a download has started there.
$aliasHashed = @()
if ($aliasDirs.Count) {
  $weights = @($entries | Where-Object { $_.Sha })
  if (-not $weights.Count) { $weights = $entries }
  function Get-HeldCopy([string]$dir) {
    # $null when $dir holds no copy; else the files nothing there vouches for (to hash before use).
    $ver = @{}; $whole = @{}
    $m = Join-Path $dir ".hfget-manifest$recMark"
    if (Test-Path -LiteralPath $m -PathType Leaf) {
      foreach ($line in [IO.File]::ReadAllLines($m)) { $t = $line.Split("`t", 2); if ($t.Count -eq 2) { $ver[$t[1]] = $t[0]; $whole[$t[1]] = $true } }
    }
    $l = Join-Path $dir ".hfget-partial$recMark"
    if (Test-Path -LiteralPath $l -PathType Leaf) {
      foreach ($line in [IO.File]::ReadAllLines($l)) { $t = $line.Split("`t", 3); if ($t.Count -eq 3) { $ver[$t[2]] = $t[1]; $whole[$t[2]] = $t[0] -eq 'done' } }
    }
    $unchecked = New-Object System.Collections.Generic.List[object]
    foreach ($e in $weights) {
      $base = @($joins | Where-Object { @($splits[$_] | Where-Object { [string]$_.path -eq $e.Path }).Count }) | Select-Object -First 1
      if ($base -and (Test-Path -LiteralPath (Join-Path $dir ('.hfget-joined-' + ($base -replace '[\\/]', '_'))) -PathType Leaf) -and
          (Test-Path -LiteralPath (Join-Path $dir ($base -replace '/', '\')) -PathType Leaf)) { continue }
      $p = Join-Path $dir ($e.Path -replace '/', '\')
      if (-not (Test-Path -LiteralPath $p -PathType Leaf) -or (Get-Item -LiteralPath $p).Length -ne $e.Size) { return $null }
      if ($ver.ContainsKey($e.Path) -and $ver[$e.Path] -ne $e.Key) { return $null }
      if (-not $whole[$e.Path] -and $e.Sha) { $unchecked.Add($e) }
    }
    return ,$unchecked.ToArray()
  }
  $what = if ($Only) { $Only } else { "the files of $Repo" }
  $current = Get-HeldCopy $Dest
  $started = (Test-Path -LiteralPath (Join-Path $Dest ".hfget-partial$recMark")) -or
             @($weights | Where-Object { Test-Path -LiteralPath (Join-Path $Dest ($_.Path -replace '/', '\')) }).Count -gt 0
  if ($null -ne $current -or $started) {
    Write-Output "hfget: ${what}: under the current name, $Repo, in $Dest$(if ($null -eq $current) { ' (a download started there)' })"
  } else {
    $chosen = $null
    for ($i = 0; $i -lt $aliasDirs.Count -and -not $chosen; $i++) {
      $unchecked = Get-HeldCopy $aliasDirs[$i]
      if ($null -eq $unchecked) { continue }
      $ok = $true
      if (-not $Plan) {
        foreach ($e in $unchecked) {
          Write-Output "hfget: checking $($e.Path) under the old name $($aliasFrom[$i]) against its sha256 (no record of it)"
          if ((Get-Sha256 (Join-Path $aliasDirs[$i] ($e.Path -replace '/', '\'))) -ne $e.Sha) {
            Write-Output "hfget: $($e.Path) under the old name does not match its sha256; that copy is left as it is and not used"
            $ok = $false
            break
          }
        }
      }
      if ($ok) { $chosen = $i; $aliasHashed = $(if ($Plan) { @() } else { @($unchecked) }) }
    }
    if ($null -ne $chosen) {
      Write-Output "hfget: ${what}: found under the old name $($aliasFrom[$chosen]), in $($aliasDirs[$chosen]); used there (nothing is moved or renamed)"
      $Dest = $aliasDirs[$chosen]
    } else {
      Write-Output "hfget: ${what}: not under $Repo or its old name ($($aliasFrom -join ', ')); a download goes to the current name's folder, $Dest"
    }
  }
  Write-Resolved $Dest
}

# An absolute provider path: curl and the .NET calls below resolve a relative one against the
# process directory, which is not PowerShell's, and Resolve-Path's .Path gives a UNC one back as
# FileSystem::\\server\share.
$Dest = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Dest)
if (-not $Plan) { [void][System.IO.Directory]::CreateDirectory($Dest) }
$mark = if ($Only) { '-' + ($Only -replace '[\\/]', '_') } else { '' }
$manifest = Join-Path $Dest ".hfget-manifest$mark"
$manTmp = "$manifest.tmp"
if ($downloadGate) { $manTmp = "$manifest.tmp-$PID" }
$ledger = Join-Path $Dest ".hfget-partial$mark"
$recorded = @{}
if (Test-Path -LiteralPath $manifest) {
  foreach ($line in Get-Content -LiteralPath $manifest) {
    $t = $line.Split("`t", 2)
    if ($t.Count -eq 2) { $recorded[$t[1]] = $t[0] }
  }
}
# The ledger's lines are <part|done> <key> <path>, appended as the run goes; the last for a path wins.
$progress = @{}
if (Test-Path -LiteralPath $ledger) {
  foreach ($line in Get-Content -LiteralPath $ledger) {
    $t = $line.Split("`t", 3)
    if ($t.Count -eq 3) { $progress[$t[2]] = $t }
  }
}

function Local-Path([string]$p) { Join-Path $Dest ($p -replace '/', '\') }

function Add-Progress([string]$state, $e) {
  Add-Content -LiteralPath $ledger -Value ("{0}`t{1}`t{2}" -f $state, $e.Key, $e.Path) -Encoding ASCII -ErrorAction Stop
  $script:progress[$e.Path] = @($state, $e.Key, $e.Path)
}
# A copy under an old name checked against its sha256 above is recorded there, so it is not hashed again.
foreach ($e in $aliasHashed) { Add-Progress 'done' $e }

# THE FREE SPACE OF THE VOLUME THE BYTES LAND ON, which is not always the one the path names: a
# store's <owner>\<repo> is often a junction to another drive (D:\models\hf\... to C:\models\hf\...),
# and a folder can have a volume mounted on it. From the nearest folder that exists, each junction
# or symbolic link on the way is followed to its target; a drive root then answers through
# DriveInfo (the caller's quota, as Explorer shows), a volume mounted on a folder through
# Win32_Volume. $null when nothing can say (a \\server\share, say), and the run goes ahead unchecked.
function Get-FreeBytes([string]$dir) {
  try { return Find-FreeBytes $dir } catch { return $null }
}
function Find-FreeBytes([string]$dir) {
  # Up to the path's own root and no further (Split-Path past a share's root gives '\', the
  # current drive's).
  $p = [System.IO.Path]::GetFullPath($dir)
  $top = [System.IO.Path]::GetPathRoot($p).TrimEnd('\')
  while (-not (Test-Path -LiteralPath $p -PathType Container)) {
    if (-not $top -or $p.TrimEnd('\') -eq $top) { return $null }
    $p = Split-Path -Parent $p
  }
  for ($hop = 0; $hop -lt 32; $hop++) {
    $root = [System.IO.Path]::GetPathRoot($p)
    $rest = @($p.Substring($root.Length).Split([char[]]'\/', [StringSplitOptions]::RemoveEmptyEntries))
    $cur = $root
    $moved = $false
    for ($i = 0; $i -lt $rest.Count; $i++) {
      $cur = Join-Path $cur $rest[$i]
      $it = Get-Item -LiteralPath $cur -Force -ErrorAction SilentlyContinue
      if (-not $it -or -not ($it.Attributes -band [System.IO.FileAttributes]::ReparsePoint)) { continue }
      # Windows PowerShell gives the target as an array, PowerShell 7 as a string; a reparse point of
      # another kind (a cloud placeholder, say) has none and stays on this volume.
      $t = [string](@($it.Target) | Select-Object -First 1)
      if (-not $t) { continue }
      if ($t -match 'Volume\{[0-9A-Fa-f-]+\}') {
        $id = "\\?\$($Matches[0])\"
        try {
          $v = Get-CimInstance -ClassName Win32_Volume -ErrorAction Stop | Where-Object { $_.DeviceID -eq $id } | Select-Object -First 1
          if ($v -and $null -ne $v.FreeSpace) { return [int64]$v.FreeSpace }
        } catch { }
        return $null
      }
      if (-not [System.IO.Path]::IsPathRooted($t)) { $t = Join-Path (Split-Path -Parent $cur) $t }
      if ($i + 1 -lt $rest.Count) { $t = Join-Path $t ($rest[($i + 1)..($rest.Count - 1)] -join '\') }
      $p = [System.IO.Path]::GetFullPath($t)
      $moved = $true
      break
    }
    if (-not $moved) { break }
  }
  $root = [System.IO.Path]::GetPathRoot($p)
  if ($root -match '^[A-Za-z]:\\?$') {
    try { return [int64](New-Object System.IO.DriveInfo($root)).AvailableFreeSpace } catch { }
  }
  return $null
}

# DELETE access with every sharing mode granted fails exactly when another process holds the file
# without FILE_SHARE_DELETE -- an engine serving this copy -- which is when Remove-Item would. .NET
# asks for it by FileSystemRights: Windows PowerShell's FileStream takes them, PowerShell 7's
# FileSystemAclExtensions.Create does.
function Test-InUse([string]$p) {
  if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { return $false }
  $s = $null
  try {
    $share = [System.IO.FileShare]'ReadWrite, Delete'
    $rights = [System.Security.AccessControl.FileSystemRights]::Delete
    if ($PSVersionTable.PSEdition -eq 'Core') {
      $s = [System.IO.FileSystemAclExtensions]::Create([System.IO.FileInfo]$p, [System.IO.FileMode]::Open, $rights, $share, 4096, [System.IO.FileOptions]::None, $null)
    } else {
      $s = New-Object System.IO.FileStream($p, [System.IO.FileMode]::Open, $rights, $share, 4096, [System.IO.FileOptions]::None)
    }
    return $false
  } catch {
    return (Test-Path -LiteralPath $p)
  } finally {
    if ($s) { $s.Dispose() }
  }
}

# SPLIT CONTAINERS: which part is whose, and whether a run joined and verified the set before (its
# .hfget-joined record names the same parts at the same keys, and the joined file has their length).
# Such a set's parts are 'joined': kept as the joined file, whether or not the parts are still here.
$entryOf = @{}
foreach ($e in $entries) { $entryOf[$e.Path] = $e }
$partOf = @{}
$joinState = @{}
foreach ($b in $joins) {
  $paths = @($splits[$b] | ForEach-Object { [string]$_.path })
  foreach ($pp in $paths) { $partOf[$pp] = $b }
  $size = [int64]0
  foreach ($pp in $paths) { $size += $entryOf[$pp].Size }
  $rec = Join-Path $Dest (".hfget-joined-" + ($b -replace '[\\/]', '_'))
  $out = Local-Path $b
  $ok = $false
  if ((Test-Path -LiteralPath $rec -PathType Leaf) -and (Test-Path -LiteralPath $out -PathType Leaf) -and
      (Get-Item -LiteralPath $out).Length -eq $size) {
    $said = @{}
    foreach ($line in [IO.File]::ReadAllLines($rec)) {
      $t = $line.Split("`t", 2)
      if ($t.Count -eq 2 -and $t[0] -ne 'sha256') { $said[$t[1]] = $t[0] }
    }
    $ok = $said.Count -eq $paths.Count
    foreach ($pp in $paths) { if ($said[$pp] -ne $entryOf[$pp].Key) { $ok = $false } }
  }
  $joinState[$b] = [pscustomobject]@{ Parts = $paths; Size = $size; Record = $rec; Out = $out; Done = $ok }
}

# WHAT THE LOCAL BYTES ARE decides what is done with them: the ledger's word when a run touched
# the file since the manifest, else the manifest's, else unknown. Resuming a file of another
# version gives the right length and the wrong bytes (or, when it shrank, curl's 416 forever), so
# only a short file of the version being fetched is resumed; one that is longer, or of another
# version, is fetched whole. A whole file nothing vouches for is hashed once, here.
$work = New-Object System.Collections.Generic.List[object]
foreach ($e in $entries) {
  $lp = Local-Path $e.Path
  if ($partOf.ContainsKey($e.Path) -and $joinState[$partOf[$e.Path]].Done) {
    $work.Add([pscustomobject]@{ Entry = $e; Local = $lp; Len = [int64]-1; Act = 'joined'; Why = $partOf[$e.Path] })
    continue
  }
  $len = [int64]-1
  if (Test-Path -LiteralPath $lp -PathType Leaf) { $len = (Get-Item -LiteralPath $lp).Length }
  $ver = ''; $whole = $false
  if ($progress.ContainsKey($e.Path)) { $ver = $progress[$e.Path][1]; $whole = $progress[$e.Path][0] -eq 'done' }
  elseif ($recorded.ContainsKey($e.Path)) { $ver = $recorded[$e.Path]; $whole = $true }
  $act = 'keep'; $why = ''
  if ($len -lt 0) { $act = 'new' }
  elseif ($len -gt $e.Size) { $act = 'fresh'; $why = 'longer than the listing' }
  elseif ($ver -and $ver -ne $e.Key) { $act = 'fresh'; $why = 'changed upstream' }
  elseif ($len -lt $e.Size) { $act = 'resume' }
  elseif (-not $whole -and $e.Sha) {
    # -Plan records nothing; a real run hashes it here, once.
    if ($Plan) { $why = 'whole; its sha256 is checked before it is kept' }
    else {
      Write-Output "hfget: checking $($e.Path) against its sha256 (no record of it)"
      if ((Get-Sha256 $lp) -eq $e.Sha) { Add-Progress 'done' $e }
      else { $act = 'fresh'; $why = 'sha256 mismatch' }
    }
  }
  $work.Add([pscustomobject]@{ Entry = $e; Local = $lp; Len = $len; Act = $act; Why = $why })
}

# WHAT IS STILL TO FETCH, not the repo's size: a warm cache must not read as a download that does
# not fit. A file counts from its local length, and whole when it is fetched again.
$todo = [int64]0
$need = [int64]0
foreach ($p in $work) {
  $need += $p.Entry.Size
  if ($p.Act -eq 'resume') { $todo += $p.Entry.Size - $p.Len }
  elseif ($p.Act -ne 'keep' -and $p.Act -ne 'joined') { $todo += $p.Entry.Size }
}
# A join still to make writes the whole container beside its parts.
$joinBytes = [int64]0
foreach ($b in $joins) { if (-not $joinState[$b].Done) { $joinBytes += $joinState[$b].Size } }
$free = Get-FreeBytes $Dest
# THE PLAN, before anything changes: where from (repo, revision, commit), where to, each file with
# its exact size and what happens to it, and the bytes still to fetch.
Write-Output "hfget: from    $hub/$Repo, revision $Rev$(if ($commit) { ", commit $commit" } else { ' (the hub reported no commit for it)' })"
Write-Output "hfget: to      $Dest"
foreach ($p in $work) {
  $what = switch ($p.Act) {
    'keep'   { if ($p.Why) { "kept ($($p.Why))" } else { 'kept (already whole)' } }
    'new'    { 'to fetch' }
    'resume' { "to resume at byte $($p.Len)" }
    'fresh'  { "to fetch again whole ($($p.Why))" }
    'joined' { "kept (joined into $($p.Why) and verified by an earlier run)" }
  }
  Write-Output ("hfget:   {0}  {1:N0} bytes, {2}" -f $p.Entry.Path, $p.Entry.Size, $what)
}
foreach ($b in $joins) {
  $js = $joinState[$b]
  if ($js.Done) { Write-Output "hfget: $b is the $($js.Parts.Count) parts joined and verified ($($js.Record))"; continue }
  Write-Output ("hfget: {0}: {1} parts, joined after the fetch into {2} ({3:N0} bytes) and checked against {4}; the parts are then {5}" -f
                $b, $js.Parts.Count, $js.Out, $js.Size, $splitSums[$b], $(if ($KeepParts) { 'kept (-KeepParts)' } else { 'deleted' }))
}
Write-Output ("hfget: {0} file(s), {1:N0} bytes ({2:N2} GiB); {3:N0} bytes ({4:N2} GiB) to fetch" -f $entries.Count, $need, ($need / 1GB), $todo, ($todo / 1GB))
if ($joinBytes -gt 0) { Write-Output ("hfget: and {0:N0} bytes ({1:N2} GiB) for the joined copy beside the parts" -f $joinBytes, ($joinBytes / 1GB)) }
if ($haveSt -gt 0) { Write-Output 'hfget: safetensors present, pickle weight formats skipped' }
if ($null -eq $free) {
  [Console]::Error.WriteLine('hfget: warning: free space on the destination cannot be measured; going ahead')
} else {
  Write-Output ("hfget: {0:N1} GiB free on the destination volume" -f ($free / 1GB))
  if ($todo + $joinBytes -gt $free) { [Console]::Error.WriteLine('hfget: THE DOWNLOAD DOES NOT FIT'); exit 3 }
}
if ($Plan) { Write-Output 'hfget: -Plan: nothing was fetched or changed'; exit 0 }
if ($downloadGate) { Assert-DownloadContinues }
if ($downloadState) {
  $downloadTotal = $todo
  $downloadClock.Restart()
  Publish-DownloadState 'transferring'
}

# A FILE TO BE REPLACED THAT ANOTHER PROCESS HOLDS stops the run before anything changes: deleting
# the rest would leave neither revision whole, and exit 3 lets hf_model.cpp serve the copy as is.
$stale = @($work | Where-Object { $_.Act -eq 'fresh' })
foreach ($p in $stale) {
  if ($downloadGate) { Assert-DownloadContinues }
  if (Test-InUse $p.Local) {
    [Console]::Error.WriteLine("hfget: $($p.Entry.Path) is to be fetched again ($($p.Why)) but another process has it open; nothing was changed")
    exit 3
  }
}
foreach ($b in $joins) {
  $js = $joinState[$b]
  if (-not $js.Done -and (Test-Path -LiteralPath $js.Out) -and (Test-InUse $js.Out)) {
    [Console]::Error.WriteLine("hfget: $b is to be joined again but another process has $($js.Out) open; nothing was changed")
    exit 3
  }
}

# From the first change on, the directory is no longer the copy the manifest vouches for, and
# hf_model.cpp serves a manifest's directory when a later run exits 3. Its keys move to the ledger
# first, where the next run still finds which files are whole; from here on the exit is never 3.
$changed = $false
function Begin-Change {
  if ($script:changed) { return }
  $carry = @(foreach ($k in $recorded.Keys) { if (-not $progress.ContainsKey($k)) { "done`t$($recorded[$k])`t$k" } })
  if ($carry.Count -gt 0) { Add-Content -LiteralPath $ledger -Value $carry -Encoding ASCII -ErrorAction Stop }
  if (Test-Path -LiteralPath $manifest) { Remove-Item -LiteralPath $manifest -Force -ErrorAction Stop }
  $script:changed = $true
}

$failed = $false
# Before any transfer, so that the space they free is there and a delete that fails costs nothing
# else. The name still being there is the test: a delete Windows leaves pending behind another
# handle keeps it too, and curl would resume into it.
foreach ($p in $stale) {
  Begin-Change
  try { Remove-Item -LiteralPath $p.Local -Force -ErrorAction Stop } catch { }
  if (Test-Path -LiteralPath $p.Local) {
    [Console]::Error.WriteLine("hfget: $($p.Entry.Path) could not be deleted to fetch it again ($($p.Why))")
    $p.Act = 'failed'
    $failed = $true
  }
}

Set-Content -LiteralPath $manTmp -Value $null -Encoding ASCII
$running = New-Object System.Collections.Generic.List[object]

# TRIES WITHIN A RUN RESUME TOO. curl's own --retry with -C - takes the offset once, when curl
# starts, and asked every retry for the file from byte 0 (seen 2026-11-20: six tries, no Range), so
# a flaky link lost a big file's progress inside one run. Each try here is a curl of its own with
# -C -, which reads the partial file's length as it starts: one try and five more, 5 s apart, as
# curl's --retry 5 --retry-delay 5 --retry-all-errors were.
$tries = 6
$retryDelay = 5
function Start-Curl($job) {
  if ($downloadGate) { Assert-DownloadContinues }
  # One command line, quoted here: ProcessStartInfo takes the arguments as a single string. The
  # token goes on stdin (-K -), never here.
  # HTTPS alone, redirects included, unless HF_ENDPOINT names a plain http stand-in; and no globbing,
  # so a listed name with a bracket or a brace is asked for as it is (hfget.sh's hf_curl).
  $cargs = @('-sSL', '--fail', '--globoff', '-C', '-')
  if ($hub -match '^https://') { $cargs += @('--proto', '=https', '--proto-redir', '=https') }
  if ($curlCfg) { $cargs += @('-K', '-') }
  $cargs += @('-o', "`"$($job.Local)`"", "`"$($job.Url)`"")
  # Not Start-Process: it cannot hand the child a pipe for stdin. The console and the standard
  # output and error are inherited, as -NoNewWindow did.
  $psi = New-Object System.Diagnostics.ProcessStartInfo
  $psi.FileName = $curl
  $psi.Arguments = $cargs -join ' '
  $psi.UseShellExecute = $false
  $psi.RedirectStandardInput = [bool]$curlCfg
  # PowerShell 7: the config's encoding, with no preamble, for this child alone (Windows PowerShell
  # has no such property, and the console's encoding was made preamble-free above instead).
  if ($curlCfg -and $psi.PSObject.Properties['StandardInputEncoding']) { $psi.StandardInputEncoding = New-Object System.Text.UTF8Encoding($false) }
  $proc = [System.Diagnostics.Process]::Start($psi)
  if ($curlCfg) {
    # A curl that has already died is reported by its exit status in Finish-One.
    try { $proc.StandardInput.Write($curlCfg); $proc.StandardInput.Close() } catch { }
  }
  $job.Proc = $proc
  $job.Try++
}

# $false when the job was started again (a failed try with tries left and the file still short),
# $true when it is finished, kept or failed.
function Finish-One($job) {
  $job.Proc.WaitForExit()
  $e = $job.Entry
  $got = if (Test-Path -LiteralPath $job.Local -PathType Leaf) { (Get-Item -LiteralPath $job.Local).Length } else { -1 }
  if ($job.Proc.ExitCode -ne 0 -and $got -lt $e.Size -and $job.Try -lt $tries) {
    $from = [Math]::Max([int64]0, $got)
    [Console]::Error.WriteLine("hfget: $($e.Path): curl exit $($job.Proc.ExitCode) at byte $from of $($e.Size); try $($job.Try + 1) of $tries resumes there in $retryDelay s")
    if ($downloadGate) {
      for ($i = 0; $i -lt $retryDelay * 5; $i++) {
        Assert-DownloadContinues
        Start-Sleep -Milliseconds 200
      }
    } else {
      Start-Sleep -Seconds $retryDelay
    }
    Start-Curl $job
    return $false
  }
  if ($job.Proc.ExitCode -ne 0 -or $got -ne $e.Size) {
    [Console]::Error.WriteLine("hfget: $($e.Path) is $got bytes, listing says $($e.Size) (curl exit $($job.Proc.ExitCode), try $($job.Try) of $tries)")
    $script:failed = $true
    return $true
  }
  # Every LFS file is checked against the sha256 the listing claims before it is kept: the size
  # alone would take a swapped file at the same length, and a resumed one at a spliced length. A
  # mismatch deletes it -- a fresh transfer is the only repair -- and nothing reaches the manifest.
  if ($e.Sha) {
    if ($downloadState) { Publish-DownloadState 'verifying' }
    $got = Get-Sha256 $job.Local
    if ($got -ne $e.Sha) {
      [Console]::Error.WriteLine("hfget: $($e.Path) hashes to $got, the listing claims $($e.Sha)")
      try { Remove-Item -LiteralPath $job.Local -Force -ErrorAction Stop } catch { }
      $script:failed = $true
      return $true
    }
  }
  Add-Content -LiteralPath $manTmp -Value ("{0}`t{1}" -f $e.Key, $e.Path) -Encoding ASCII
  Add-Progress 'done' $e
  if ($downloadState) { $script:downloaded += $e.Size - $job.StartAt }
  return $true
}

# A job that has exited is finished or started again; with none, a short wait.
function Reap-One {
  if ($downloadGate) { Assert-DownloadContinues }
  if ($downloadState) { Publish-DownloadState 'transferring' }
  $done = $null
  foreach ($j in $running) { if ($j.Proc.HasExited) { $done = $j; break } }
  if (-not $done) { Start-Sleep -Milliseconds 200; return }
  if (Finish-One $done) { [void]$running.Remove($done) }
}

foreach ($p in $work) {
  if ($downloadGate) { Assert-DownloadContinues }
  $e = $p.Entry
  if ($p.Act -eq 'failed') { continue }
  if ($p.Act -eq 'joined') {
    Write-Output "  = $($e.Path) (joined into $($p.Why))"
    Add-Content -LiteralPath $manTmp -Value ("{0}`t{1}" -f $e.Key, $e.Path) -Encoding ASCII
    continue
  }
  if ($p.Act -eq 'keep') {
    Write-Output "  = $($e.Path)"
    Add-Content -LiteralPath $manTmp -Value ("{0}`t{1}" -f $e.Key, $e.Path) -Encoding ASCII
    continue
  }
  # curl would write through a symbolic link, into whatever file it names (a dangling one too).
  $link = Get-Item -LiteralPath $p.Local -Force -ErrorAction SilentlyContinue
  if ($link -and $link.LinkType -eq 'SymbolicLink') {
    [Console]::Error.WriteLine("hfget: refusing to write through symlink '$($p.Local)'")
    $failed = $true
    continue
  }
  if ($p.Act -eq 'fresh') { Write-Output "  ~ $($e.Path) ($($p.Why), fetching it whole)" }
  elseif ($p.Act -eq 'resume') { Write-Output "  + $($e.Path) (resuming at $($p.Len) of $($e.Size))" }
  else { Write-Output "  > $($e.Path)" }
  Begin-Change
  Add-Progress 'part' $e
  [void][System.IO.Directory]::CreateDirectory([System.IO.Path]::GetDirectoryName($p.Local))
  $url = "$hub/$Repo/resolve/$at/$($e.Path)"
  while ($running.Count -ge $jobs) { Reap-One }
  $startAt = if ($p.Act -eq 'resume') { $p.Len } else { [int64]0 }
  $job = [pscustomobject]@{ Proc = $null; Entry = $e; Local = $p.Local; Url = $url; Try = 0; Resumed = ($p.Act -eq 'resume'); StartAt = $startAt }
  Start-Curl $job
  $running.Add($job)
}
while ($running.Count -gt 0) { Reap-One }

# THE JOINS, once every part is here and whole: each part's sha256 (the listing's, which the fetch
# or an earlier run checked the bytes against) must be SHA256SUMS' line for it; the parts are then
# written in order into <name>.rad.joining while it is hashed, and it becomes <name>.rad only when
# that hash is SHA256SUMS' line for the joined file. A failure leaves the parts as they are.
function Join-Split([string]$b) {
  if ($downloadGate) { Assert-DownloadContinues }
  if ($downloadState) { Publish-DownloadState 'verifying' }
  $js = $joinState[$b]
  $want = @{}
  foreach ($line in [IO.File]::ReadAllLines((Local-Path $splitSums[$b]))) {
    if ($line -match '^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$') { $want[(($Matches[2] -split '[\\/]')[-1])] = $Matches[1].ToLowerInvariant() }
  }
  $leaf = ($b -split '/')[-1]
  if (-not $want.ContainsKey($leaf)) {
    [Console]::Error.WriteLine("hfget: $($splitSums[$b]) has no line for $leaf, so the join cannot be checked")
    $script:failed = $true; return
  }
  foreach ($pp in $js.Parts) {
    $l = ($pp -split '/')[-1]
    $have = $entryOf[$pp].Sha
    if (-not $have) { $have = Get-Sha256 (Local-Path $pp) }
    if (-not $want.ContainsKey($l) -or $have -ne $want[$l]) {
      [Console]::Error.WriteLine("hfget: $pp is sha256 $have, and $($splitSums[$b]) says $(if ($want.ContainsKey($l)) { $want[$l] } else { 'nothing about it' })")
      $script:failed = $true; return
    }
  }
  Write-Output "hfget: joining the $($js.Parts.Count) parts of $b, each matching $($splitSums[$b])"
  $tmpOut = "$($js.Out).joining"
  $alg = $null
  try { $alg = New-Object System.Security.Cryptography.SHA256Cng } catch { $alg = [System.Security.Cryptography.SHA256]::Create() }
  $buf = New-Object byte[] (8MB)
  try {
    $o = [System.IO.FileStream]::new($tmpOut, [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None, 1MB)
    try {
      foreach ($pp in $js.Parts) {
        $i = [System.IO.FileStream]::new((Local-Path $pp), [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::Read, 1MB, [System.IO.FileOptions]::SequentialScan)
        try {
          while (($n = $i.Read($buf, 0, $buf.Length)) -gt 0) {
            if ($downloadGate) { Assert-DownloadContinues }
            $o.Write($buf, 0, $n)
            [void]$alg.TransformBlock($buf, 0, $n, $null, 0)
          }
        } finally { $i.Dispose() }
      }
    } finally { $o.Dispose() }
    [void]$alg.TransformFinalBlock($buf, 0, 0)
    $got = [BitConverter]::ToString($alg.Hash).Replace('-', '').ToLowerInvariant()
  } finally { $alg.Dispose() }
  if ($got -ne $want[$leaf]) {
    [Console]::Error.WriteLine("hfget: the joined $b is sha256 $got, and $($splitSums[$b]) says $($want[$leaf]); the parts are kept")
    Remove-Item -LiteralPath $tmpOut -Force -ErrorAction SilentlyContinue
    $script:failed = $true; return
  }
  if (Test-Path -LiteralPath $js.Out) { Remove-Item -LiteralPath $js.Out -Force -ErrorAction Stop }
  Move-Item -LiteralPath $tmpOut -Destination $js.Out -ErrorAction Stop
  $lines = @("sha256`t$got") + @(foreach ($pp in $js.Parts) { "$($entryOf[$pp].Key)`t$pp" })
  [IO.File]::WriteAllLines("$($js.Record).tmp", [string[]]$lines, (New-Object System.Text.UTF8Encoding($false)))
  Move-Item -LiteralPath "$($js.Record).tmp" -Destination $js.Record -Force -ErrorAction Stop
  Write-Output "hfget: verified the join $($js.Out) (sha256 $got, as $($splitSums[$b]) says)"
  if ($KeepParts) { Write-Output "hfget: the parts are kept (-KeepParts)"; return }
  foreach ($pp in $js.Parts) { Remove-Item -LiteralPath (Local-Path $pp) -Force -ErrorAction Stop }
  Write-Output "hfget: deleted the $($js.Parts.Count) parts after the verified join"
}
if (-not $failed) {
  foreach ($b in $joins) {
    if ($joinState[$b].Done) { continue }
    Begin-Change
    Join-Split $b
    if ($failed) { break }
  }
}

if ($failed) {
  Remove-Item -LiteralPath $manTmp -Force
  [Console]::Error.WriteLine('hfget: incomplete -- re-run to resume')
  exit 1
}
if ($downloadGate) { Assert-DownloadContinues }
Move-Item -LiteralPath $manTmp -Destination $manifest -Force
if (Test-Path -LiteralPath $ledger) { Remove-Item -LiteralPath $ledger -Force }
$total = if ($Only) { ($entries | Measure-Object Size -Sum).Sum } else { (Get-ChildItem -LiteralPath $Dest -Recurse -File | Measure-Object Length -Sum).Sum }
Write-Output ("hfget: complete -- {0:N1} GiB in {1}" -f ($total / 1GB), $Dest)
if ($Only) { Write-Output "hfget: verified $(Local-Path $Only)" }
if ($downloadState) { Publish-DownloadState 'complete' }
exit 0
