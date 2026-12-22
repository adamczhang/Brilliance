#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: a renamed Hugging Face repository is one model under both names (win\libexec\repo-aliases.json).
  libexec\hfget.ps1 and serve.ps1 against a stand-in hub on loopback that has the repository under its
  current name only (as the real hub answers the old name with a redirect), with a small map naming a fake
  rename: the four cases (a copy under the old name only, the current name only, both, neither) for the
  fetcher's plan and its real run, either name given, an old copy checked against its sha256 before use and
  left alone when it does not match, a hub that cannot be asked, serve.ps1 -Fetch -WhatIf and -Check, and a
  profile's model: path that is not there served from the other name's folder (and not when the size is
  wrong). No card, no network beyond 127.0.0.1, fixture bytes only.
.DESCRIPTION
  ctest runs it (win\tests\CMakeLists.txt) with the radiance.exe of the build tree:
    powershell -File win\tests\repo_alias_test.ps1 -Exe build-win\hip\bin\radiance.exe
  The hub is win\tests\hub_stub.py; with no Python the test is skipped (exit 77). radiance runs only as
  --check. Exit 0 when every check holds, 1 otherwise.
#>
param([Parameter(Mandatory)][string]$Exe)
$ErrorActionPreference = 'Stop'
$win = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$serve = Join-Path $win 'serve.ps1'
$hfget = Join-Path $win 'libexec\hfget.ps1'
$Exe = (Resolve-Path -LiteralPath $Exe).Path
$py = Get-Command python.exe -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $py) { Write-Host 'repo_alias_test: no python.exe for the stand-in hub; skipped'; exit 77 }
$script:failed = 0
$script:checks = 0
function Check([bool]$ok, [string]$what) {
  $script:checks++
  if (-not $ok) { $script:failed++; Write-Host "  FAIL $what" }
}
function Has([string]$text, [string]$part) { return $text.Contains($part) }

$tmp = Join-Path ([IO.Path]::GetTempPath()) ("brl-repo-alias-test-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory $tmp | Out-Null
$hubProc = $null
$saved = @{}
foreach ($k in @('HF_ENDPOINT', 'HF_TOKEN', 'BRILLIANCE_HF_CACHE', 'HIP_VISIBLE_DEVICES', 'BRILLIANCE_SERVE_TEST_DEVICES', 'BRILLIANCE_MODEL_DRAFT',
                'BRILLIANCE_FETCH_STATE', 'BRILLIANCE_FETCH_GATE', 'BRILLIANCE_DESKTOP_FETCH_PLAN', 'BRILLIANCE_REPO_ALIASES_TEST')) {
  $saved[$k] = [Environment]::GetEnvironmentVariable($k)
}
foreach ($k in @('HF_TOKEN', 'BRILLIANCE_HF_CACHE', 'BRILLIANCE_FETCH_STATE', 'BRILLIANCE_FETCH_GATE', 'BRILLIANCE_DESKTOP_FETCH_PLAN')) {
  [Environment]::SetEnvironmentVariable($k, $null)
}
function Start-Hub {
  foreach ($f in @('port', 'log')) { Remove-Item -LiteralPath (Join-Path $tmp $f) -ErrorAction SilentlyContinue }
  $hubArgs = @('-I', "`"$(Join-Path $PSScriptRoot 'hub_stub.py')`"", '--root', "`"$(Join-Path $tmp 'hub')`"",
    '--port-file', "`"$(Join-Path $tmp 'port')`"", '--log', "`"$(Join-Path $tmp 'log')`"")
  $script:hubProc = Start-Process -FilePath $py.Source -WindowStyle Hidden -PassThru -ArgumentList $hubArgs
  for ($i = 0; $i -lt 600 -and -not (Test-Path -LiteralPath (Join-Path $tmp 'port')); $i++) { Start-Sleep -Milliseconds 100 }
  $port = [IO.File]::ReadAllText((Join-Path $tmp 'port')).Trim()
  $env:HF_ENDPOINT = "http://127.0.0.1:$port"
}
function Stop-Hub { if ($script:hubProc -and -not $script:hubProc.HasExited) { Stop-Process -Id $script:hubProc.Id -Force; $script:hubProc.WaitForExit(5000) | Out-Null } }
function HubLog { $p = Join-Path $tmp 'log'; if (Test-Path -LiteralPath $p) { [IO.File]::ReadAllText($p) } else { '' } }
function Transfers { @((HubLog) -split "`n" | Where-Object { $_ -match '^GET /\S+/resolve/\S+/m\.rad ' }).Count }
function Run([string]$script, [string[]]$a) {
  $ErrorActionPreference = 'Continue'
  $o = & powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $script @a 2>&1 | ForEach-Object { "$_" }
  $rc = $LASTEXITCODE
  $ErrorActionPreference = 'Stop'
  return [pscustomobject]@{ Out = ($o -join "`n"); Rc = $rc }
}
function Sha([string]$p) { (Get-FileHash -Algorithm SHA256 -LiteralPath $p).Hash.ToLowerInvariant() }
function Put([string]$path, [byte[]]$bytes) { [void][IO.Directory]::CreateDirectory((Split-Path -Parent $path)); [IO.File]::WriteAllBytes($path, $bytes) }
function Said([string]$file) { if (Test-Path -LiteralPath $file) { ([IO.File]::ReadAllText($file)).Trim() } else { '' } }

try {
  # The hub has the repository under its current name only; the map names the rename.
  $rng = New-Object Random 23
  $body = New-Object byte[] 262144; $rng.NextBytes($body)
  Put (Join-Path $tmp 'hub\brl-new\model\m.rad') $body
  $src = Join-Path $tmp 'hub\brl-new\model\m.rad'
  $sha = Sha $src
  $map = Join-Path $tmp 'aliases.json'
  [IO.File]::WriteAllText($map, (@{ schema = 'brilliance-repo-aliases/1'; renamed = @(@{ from = 'brl-old/model'; to = 'brl-new/model'
    verified = @(@{ revision = '0123456789abcdef0123456789abcdef01234567'; file = 'm.rad'; bytes = $body.Length; sha256 = $sha }) }) } | ConvertTo-Json -Depth 6))
  $env:BRILLIANCE_REPO_ALIASES_TEST = $map
  Start-Hub
  $rt = Join-Path $tmp 'resolved.txt'

  # ======================================================================= neither: the current name's folder
  $s = Join-Path $tmp 'neither'
  $r = Run $hfget @('brl-old/model', (Join-Path $s 'brl-old\model'), 'main', 'm.rad', '-Plan', '-ResolvedTo', $rt)
  Check ($r.Rc -eq 0 -and (Has $r.Out 'brl-old/model was renamed brl-new/model') -and (Has $r.Out "not under brl-new/model or its old name (brl-old/model); a download goes to the current name's folder, $s\brl-new\model") -and
         (Has $r.Out "hfget: to      $s\brl-new\model")) "neither, -Plan: the old name is fetched as the new one, into the new name's folder:`n$($r.Out)"
  Check ((Said $rt) -eq "$s\brl-new\model" -and -not (Test-Path -LiteralPath $s)) "neither, -Plan: -ResolvedTo names the new folder and nothing is created"
  $before = Transfers
  $r = Run $hfget @('brl-old/model', (Join-Path $s 'brl-old\model'), 'main', 'm.rad', '-ResolvedTo', $rt)
  Check ($r.Rc -eq 0 -and (Transfers) -eq $before + 1 -and (Sha (Join-Path $s 'brl-new\model\m.rad')) -eq $sha -and
         -not (Test-Path -LiteralPath (Join-Path $s 'brl-old'))) "neither: the download lands under the new name only:`n$($r.Out)"
  Check ((Said $rt) -eq "$s\brl-new\model") "neither: -ResolvedTo names the new folder"

  # ======================================================================= the old name's folder only
  $s = Join-Path $tmp 'old only'
  $old = Join-Path $s 'brl-old\model\m.rad'
  Put $old $body
  foreach ($asked in @('brl-new/model', 'brl-old/model')) {
    $r = Run $hfget @($asked, (Join-Path $s ($asked -replace '/', '\')), 'main', 'm.rad', '-Plan', '-ResolvedTo', $rt)
    Check ($r.Rc -eq 0 -and (Has $r.Out "m.rad: found under the old name brl-old/model, in $s\brl-old\model; used there (nothing is moved or renamed)") -and
           (Has $r.Out 'its sha256 is checked before it is kept') -and (Said $rt) -eq "$s\brl-old\model") "old only, -Plan, asked as ${asked}:`n$($r.Out)"
  }
  $before = Transfers
  $r = Run $hfget @('brl-new/model', (Join-Path $s 'brl-new\model'), 'main', 'm.rad', '-ResolvedTo', $rt)
  Check ($r.Rc -eq 0 -and (Transfers) -eq $before -and (Has $r.Out 'checking m.rad under the old name brl-old/model against its sha256') -and
         (Test-Path -LiteralPath (Join-Path $s 'brl-old\model\.hfget-manifest-m.rad')) -and -not (Test-Path -LiteralPath (Join-Path $s 'brl-new')) -and
         (Sha $old) -eq $sha) "old only: used in place after its sha256, nothing downloaded, nothing created under the new name:`n$($r.Out)"
  $r = Run $hfget @('brl-new/model', (Join-Path $s 'brl-new\model'), 'main', 'm.rad')
  Check ($r.Rc -eq 0 -and (Transfers) -eq $before -and -not (Has $r.Out 'checking m.rad')) "old only: its record is kept, so it is not hashed again:`n$($r.Out)"

  # ======================================================================= the current name's folder only
  $s = Join-Path $tmp 'new only'
  Put (Join-Path $s 'brl-new\model\m.rad') $body
  $before = Transfers
  $r = Run $hfget @('brl-old/model', (Join-Path $s 'brl-old\model'), 'main', 'm.rad', '-ResolvedTo', $rt)
  Check ($r.Rc -eq 0 -and (Transfers) -eq $before -and (Has $r.Out "m.rad: under the current name, brl-new/model, in $s\brl-new\model") -and
         (Said $rt) -eq "$s\brl-new\model" -and -not (Test-Path -LiteralPath (Join-Path $s 'brl-old'))) "new only, asked by the old name:`n$($r.Out)"

  # ======================================================================= both: the current name wins
  $s = Join-Path $tmp 'both'
  Put (Join-Path $s 'brl-new\model\m.rad') $body
  Put (Join-Path $s 'brl-old\model\m.rad') $body
  $r = Run $hfget @('brl-new/model', (Join-Path $s 'brl-new\model'), 'main', 'm.rad', '-ResolvedTo', $rt)
  Check ($r.Rc -eq 0 -and (Transfers) -eq $before -and (Said $rt) -eq "$s\brl-new\model" -and
         -not (Test-Path -LiteralPath (Join-Path $s 'brl-old\model\.hfget-manifest-m.rad'))) "both: the current name's copy, the old one untouched:`n$($r.Out)"

  # ======================================================================= an old copy that does not match
  $s = Join-Path $tmp 'old bad'
  $bad = [byte[]]$body.Clone(); $bad[100] = $bad[100] -bxor 0xff
  Put (Join-Path $s 'brl-old\model\m.rad') $bad
  $badSha = Sha (Join-Path $s 'brl-old\model\m.rad')
  $r = Run $hfget @('brl-new/model', (Join-Path $s 'brl-new\model'), 'main', 'm.rad', '-ResolvedTo', $rt)
  Check ($r.Rc -eq 0 -and (Has $r.Out 'does not match its sha256; that copy is left as it is and not used') -and
         (Sha (Join-Path $s 'brl-new\model\m.rad')) -eq $sha -and (Sha (Join-Path $s 'brl-old\model\m.rad')) -eq $badSha -and
         (Said $rt) -eq "$s\brl-new\model") "a mismatching old copy: left alone, the download goes to the new name:`n$($r.Out)"
  # A recorded old copy at another key is not a copy of this one either (no hash needed to say so).
  $s = Join-Path $tmp 'old other key'
  Put (Join-Path $s 'brl-old\model\m.rad') $body
  [IO.File]::WriteAllText((Join-Path $s 'brl-old\model\.hfget-manifest-m.rad'), "sha256:$('0' * 64)`tm.rad`n")
  $r = Run $hfget @('brl-new/model', (Join-Path $s 'brl-new\model'), 'main', 'm.rad', '-Plan', '-ResolvedTo', $rt)
  Check ($r.Rc -eq 0 -and (Has $r.Out 'not under brl-new/model') -and (Said $rt) -eq "$s\brl-new\model") "an old copy recorded at another key is not used:`n$($r.Out)"

  # ======================================================================= a destination of the caller's own
  $own = Join-Path $tmp 'my folder'
  $r = Run $hfget @('brl-old/model', $own, 'main', 'm.rad', '-Plan', '-ResolvedTo', $rt)
  Check ($r.Rc -eq 0 -and (Said $rt) -eq $own -and -not (Has $r.Out 'found under')) "a destination outside <store>\<owner>\<repo> is used as given:`n$($r.Out)"

  # ======================================================================= serve.ps1 -Fetch
  $env:BRILLIANCE_SERVE_TEST_DEVICES = '0:33:1,1:6:0,2:3:0,3:9:0,4:32:0'
  $env:HIP_VISIBLE_DEVICES = $null
  $profile = Join-Path $tmp 'renamed.yaml'
  [IO.File]::WriteAllText($profile, "# brilliance-fetch: brl-new/model main m.rad`nserver:`n  port: 18393`nmodels:`n  a:`n    model: C:/nowhere/m.rad`n")
  $store = Join-Path $tmp 'old only'
  $oldPath = Join-Path $store 'brl-old\model\m.rad'
  $before = Transfers
  $r = Run $serve @($profile, '-Fetch', '-ModelDir', $store, '-Cpu', '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out 'found under the old name brl-old/model') -and (Has $r.Out "BRILLIANCE_MODEL_PATH=$oldPath")) "-Fetch -WhatIf plans the old name's copy:`n$($r.Out)"
  $r = Run $serve @($profile, '-Fetch', '-ModelDir', $store, '-Cpu', '-Check', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "model a = $oldPath, tp 1") -and (Transfers) -eq $before) "-Fetch serves the old name's copy and downloads nothing:`n$($r.Out)"
  # No hub: the complete copy under the old name is still served (hfget exit 3).
  Stop-Hub
  $r = Run $serve @($profile, '-Fetch', '-ModelDir', $store, '-Cpu', '-Check', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out 'serving the copy a complete fetch left') -and (Has $r.Out "model a = $oldPath, tp 1")) "no hub: the old name's complete copy is served:`n$($r.Out)"
  Start-Hub
  $r = Run $serve @($profile, '-Fetch', '-ModelDir', (Join-Path $tmp 'neither'), '-Cpu', '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out 'under the current name') -and (Has $r.Out "BRILLIANCE_MODEL_PATH=$(Join-Path $tmp 'neither\brl-new\model\m.rad')")) "-Fetch -WhatIf with the new name's copy:`n$($r.Out)"

  # ======================================================================= a profile's model: that is not there
  $fresh = Join-Path $tmp 'unrecorded'
  $unrec = Join-Path $fresh 'brl-old\model\m.rad'
  Put $unrec $body
  $byPath = Join-Path $tmp 'bypath.yaml'
  [IO.File]::WriteAllText($byPath, "server:`n  port: 18394`nmodels:`n  a:`n    model: $(($fresh -replace '\\', '/'))/brl-new/model/m.rad`n")
  $r = Run $serve @($byPath, '-Cpu', '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "using $unrec, the same file under the repository's old name brl-old/model (its size matches; it has no download record") -and
         (Has $r.Out "BRILLIANCE_MODEL_PATH=$unrec")) "model: under the new name, found under the old one:`n$($r.Out)"
  $r = Run $serve @($byPath, '-Cpu', '-Check', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "model a = $unrec, tp 1")) "radiance reads the old name's copy:`n$($r.Out)"
  $oldYaml = Join-Path $tmp 'oldpath.yaml'
  [IO.File]::WriteAllText($oldYaml, "server:`n  port: 18395`nmodels:`n  a:`n    model: $((Join-Path $tmp 'new only') -replace '\\', '/')/brl-old/model/m.rad`n")
  $newCopy = Join-Path $tmp 'new only\brl-new\model\m.rad'
  $r = Run $serve @($oldYaml, '-Cpu', '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "using $newCopy, the same file under the repository's current name brl-new/model") -and
         (Has $r.Out "BRILLIANCE_MODEL_PATH=$newCopy")) "model: under the old name, found under the new one:`n$($r.Out)"
  # Another size: not the same file, so not used (radiance then refuses the missing path as before).
  Put $unrec ([byte[]]$body[0..1023])
  $r = Run $serve @($byPath, '-Cpu', '-WhatIf', '-Exe', $Exe)
  Check ((Has $r.Out "is 1024 bytes, not the $($body.Length)") -and -not (Has $r.Out "BRILLIANCE_MODEL_PATH=$unrec")) "model: fallback refuses a copy of another size:`n$($r.Out)"
  # A profile of several models: named, not substituted.
  Put $unrec $body
  $multi = Join-Path $tmp 'multi.yaml'
  [IO.File]::WriteAllText($multi, "server:`n  port: 18396`nmodels:`n  a:`n    model: $(($fresh -replace '\\', '/'))/brl-new/model/m.rad`n  b:`n    model: $(($fresh -replace '\\', '/'))/brl-new/model/m.rad`n")
  $r = Run $serve @($multi, '-Cpu', '-WhatIf', '-Exe', $Exe)
  Check ((Has $r.Out "note: model a's model:") -and (Has $r.Out "-ModelName a") -and -not (Has $r.Out "BRILLIANCE_MODEL_PATH=$unrec")) "several models: the copy is named, not substituted:`n$($r.Out)"
} finally {
  Stop-Hub
  foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
  Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
Write-Host "repo_alias_test: $($script:checks - $script:failed) of $($script:checks) checks hold"
if ($script:failed) { exit 1 }
exit 0
