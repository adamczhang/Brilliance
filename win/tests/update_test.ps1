#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: serve.ps1 -Update and the launch notice (win\libexec\update.ps1) against fake releases
  served from files -- a fresh unzipped package that is up to date, its first update (the folder
  becomes versions\ + current, the user's profiles and files kept), a checksum mismatch, a missing
  .sha256 and a package that does not hold together refused with nothing changed, a running server
  refused (by its path through a junction too), the next update and the pruning, -Rollback, an
  interrupted switch repaired, the channel, a Scoop-style layout, and the notice's once-a-day cache,
  its opt-outs and its silence offline. Junctions are only ever unlinked: their targets survive.
.DESCRIPTION
  ctest runs it (win\tests\CMakeLists.txt); no build, no card, no network:
    powershell -File win\tests\update_test.ps1
  The packages are fixtures (a stub bin\radiance.exe that never runs, the checkout's serve.ps1 and
  update.ps1, a MANIFEST.json), zipped with Windows' tar.exe; the release list is a JSON file named
  by BRILLIANCE_UPDATE_API (a file: URI), and BRILLIANCE_UPDATE_TEST_PROCS stands in for the running
  processes. An elevated update.ps1 ignores both and would ask GitHub, so this refuses to run in an
  elevated shell; the elevated case runs here with the elevation test and the download replaced.
  Writes under RAD_TEST_TMPDIR (else the system temp folder). Exit 0 when every check holds, 1
  otherwise.
#>
$ErrorActionPreference = 'Stop'
if ((New-Object Security.Principal.WindowsPrincipal ([Security.Principal.WindowsIdentity]::GetCurrent())).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
  Write-Host 'update_test: run it from a shell that is not elevated (an elevated update takes releases from GitHub only)'
  exit 1
}
$win = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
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
$env:BRILLIANCE_NO_UPDATE_CHECK = $null
$env:LOCALAPPDATA = Join-Path $tmp 'localappdata'
New-Item -ItemType Directory $env:LOCALAPPDATA | Out-Null
$tar = Join-Path $env:SystemRoot 'System32\tar.exe'

# A package folder of version $ver: what -Update checks for, and the scripts under test.
function New-Package([string]$dir, [string]$ver, [switch]$MissingScheduler, [string]$Variant = '',
                     [switch]$BundledAcp, [string[]]$OmitFiles = @(), [switch]$WithLegacyCli, [switch]$EmptyStub) {
  WriteText (Join-Path $dir 'bin\radiance.exe') "stub radiance $ver"
  WriteText (Join-Path $dir 'bin\amdhip64_7.dll') "stub runtime $ver"
  WriteText (Join-Path $dir 'profiles\alpha.yaml') "# alpha $ver`nserver:`n  port: 8000`n"
  WriteText (Join-Path $dir 'profiles\beta.yaml') "# beta $ver`n"
  WriteText (Join-Path $dir 'share\radiance\kernels\k.txt') "kernels $ver"
  WriteText (Join-Path $dir 'share\radiance-q4g\kernels\q4g_kernels.dll') "q4g plugin $ver"
  WriteText (Join-Path $dir 'tools\stop-server.ps1') "# stop-server $ver"
  WriteText (Join-Path $dir 'tools\serve-bg.ps1') "# serve-bg $ver"
  WriteText (Join-Path $dir 'runtime\python\python.exe') "python stub $ver"
  WriteText (Join-Path $dir 'Brilliance Desktop.exe') "desktop launcher $ver"
  WriteText (Join-Path $dir 'Brilliance Server.cmd') "@echo off`r`nrem launcher $ver`r`n"
  WriteText (Join-Path $dir 'PREVIEW.md') "# Preview $ver"
  if ([version]($ver -split '-')[0] -ge [version]'0.4.3' -and -not $MissingScheduler) {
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
  Copy-Item (Join-Path $win 'serve.ps1') (Join-Path $dir 'serve.ps1')
  [void][IO.Directory]::CreateDirectory((Join-Path $dir 'libexec\brilliance'))
  Copy-Item (Join-Path $win 'libexec\update.ps1') (Join-Path $dir 'libexec\brilliance\update.ps1')
  Copy-Item (Join-Path $win 'libexec\settings.ps1') (Join-Path $dir 'libexec\brilliance\settings.ps1')
  Copy-Item (Join-Path $win 'libexec\activation.ps1') (Join-Path $dir 'libexec\brilliance')
  Copy-Item (Join-Path $win 'cmake\package.tsv') (Join-Path $dir 'libexec\brilliance')
  if ($ver -eq '2026.12.13') {
    WriteText (Join-Path $dir 'dashboard/goose_cli.py') '# optional CLI installer'
    foreach ($name in 'dashboard/goose_cron.py', 'dashboard/goose_schedule_store.py', 'dashboard/goose_scheduled_run.py',
                      'tools/goose/goose-acp.exe', 'runtime/brt/radiance.exe', 'dashboard/model_plugins.py', 'libexec/brilliance/native-local.yaml') {
      WriteText (Join-Path $dir $name) "stub $name $ver"
    }
  }
  $files = [ordered]@{}
  foreach ($f in (Get-ChildItem -LiteralPath $dir -Recurse -File | Sort-Object FullName)) {
    $files[$f.FullName.Substring($dir.Length + 1).Replace('\', '/')] = Sha $f.FullName
  }
  $m = [ordered]@{ package = "Brilliance-$ver-abcdef1-win64$(if ($Variant) { "-$Variant" })"; brilliance = $ver; files = $files }
  if ($ver -eq '2026.12.13') {
    $m.source_commit = 'a' * 40
    $m.goose_scheduler = @{runtime='native-acp'; delivery='optional'; launcher_sha256=$files.'tools/goose/goose.exe'; executable_sha256='b' * 64}
    $m.brilliance_runtime = @{schema=2; mode='integrated'; device='brt-hip'; supervisor='runtime/brt/radiance.exe';
                              rank='bin/radiance.exe'; source_commit=$m.source_commit}
  } elseif ($BundledAcp -and -not $MissingScheduler) {
    $m.goose_scheduler = @{runtime='native-acp'; delivery='bundled-acp'; launcher_sha256=$files.'tools/goose/goose.exe'}
  }
  if ($Variant) { $m.Insert(1, 'variant', $Variant) }
  [IO.File]::WriteAllText((Join-Path $dir 'MANIFEST.json'), ($m | ConvertTo-Json -Depth 4), $utf8)
}
# A release: its ZIP and .sha256 in releases\, and its entry for the release list.
# -BadSha: the .sha256 names another hash; -NoSha: none published; -ClaimVer: the package inside says
# another version. -Variant: the variant package's asset (...-win64-<variant>.zip); -AddAsset: added to the
# release already listed for that version; -InsideVariant: the variant the package inside claims, when
# it differs from its asset's name ('none' for the normal package).
$script:releases = @()
function Add-Release([string]$ver, [switch]$Pre, [switch]$BadSha, [switch]$NoSha, [string]$ClaimVer = '',
                     [string]$Tag = '', [switch]$MissingScheduler, [string]$Variant = '', [switch]$AddAsset,
                     [string]$InsideVariant = '', [switch]$BundledAcp, [string[]]$OmitFiles = @(), [switch]$WithLegacyCli, [switch]$EmptyStub) {
  $name = "Brilliance-$ver-abcdef1-win64$(if ($Variant) { "-$Variant" }).zip"
  $stage = Join-Path $tmp "stage-$ver-$([Guid]::NewGuid().ToString('N').Substring(0, 6))"
  $inside = $(if ($InsideVariant -eq 'none') { '' } elseif ($InsideVariant) { $InsideVariant } else { $Variant })
  New-Package $stage $(if ($ClaimVer) { $ClaimVer } else { $ver }) -MissingScheduler:$MissingScheduler -Variant $inside `
              -BundledAcp:$BundledAcp -OmitFiles $OmitFiles -WithLegacyCli:$WithLegacyCli -EmptyStub:$EmptyStub
  $sub = Join-Path $rel ([Guid]::NewGuid().ToString('N').Substring(0, 6))
  New-Item -ItemType Directory $sub | Out-Null
  $zip = Join-Path $sub $name
  $top = @(Get-ChildItem -LiteralPath $stage | ForEach-Object { $_.Name })
  & $tar -a -c -f $zip -C $stage @top
  if ($LASTEXITCODE -ne 0) { throw "tar failed for $ver" }
  $h = Sha $zip
  if ($BadSha) { $h = ('0' * 64) }
  $assets = @([ordered]@{ name = $name; size = (Get-Item $zip).Length; browser_download_url = ([Uri]$zip).AbsoluteUri })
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
# Every file under a folder, relative, with its hash (links not entered): a picture to compare.
function Snapshot([string]$dir) {
  $out = @()
  foreach ($f in (Get-ChildItem -LiteralPath $dir -Recurse -Force -File -ErrorAction SilentlyContinue)) { $out += "$($f.FullName.Substring($dir.Length + 1))=$(Sha $f.FullName)" }
  return (($out | Sort-Object) -join "`n")
}

try {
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

  # The user's own things in the folder.
  WriteText "$Root\profiles\mine.yaml" "# my own profile`n"
  WriteText "$Root\profiles\alpha.yaml" "# alpha, edited by me`n"
  WriteText "$Root\radiance-alpha.log" "a log of mine`n"
  WriteText "$Root\notes\todo.txt" "my notes`n"
  $keep = Join-Path $tmp 'outside target'
  WriteText "$keep\precious.txt" "outside`n"
  New-Item -ItemType Junction -Path "$Root\models-link" -Target $keep | Out-Null
  $before = Snapshot $Root

  # ============================================================== refusals leave everything as it was
  Add-Release '0.4.3' -BadSha
  $r = Run "$Root\serve.ps1" @('-Update')
  Check ($r.Rc -eq 1 -and (Has $r.Out "the release's .sha256 says") -and (Has $r.Out 'nothing was changed')) "a checksum mismatch is refused:`n$($r.Out)"
  Check ((Snapshot $Root) -eq $before -and -not (Test-Path "$Root\versions") -and -not (Test-Path "$Root\.update-tmp")) 'after the mismatch the folder is as it was'
  Add-Release '0.4.3' -NoSha
  $r = Run "$Root\serve.ps1" @('-Update')
  Check ($r.Rc -eq 1 -and (Has $r.Out 'publishes no Brilliance-0.4.3-abcdef1-win64.zip.sha256')) "a release without a .sha256 is refused:`n$($r.Out)"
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
  $st = ReadJson "$Root\update-state.json"
  Check ($st.active -eq '0.4.3' -and $st.previous -eq '0.4.2' -and -not $st.cleanup) "update-state.json: active 0.4.3, previous 0.4.2"
  Check (-not (Test-Path "$Root\.update-tmp") -and -not (Test-Path "$Root\.update.lock")) 'no temporary files are left'

  # Through the forwarder: the arguments arrive, and the user's profile is used.
  $r = Run "$Root\serve.ps1" @('-Update')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'Brilliance 0.4.3 is up to date')) "the forwarder runs current\serve.ps1 -Update:`n$($r.Out)"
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
  $cache = Join-Path $env:LOCALAPPDATA 'Brilliance\update-check.json'
  $r = Upd $N @('-Notice')
  Check ($r.Rc -eq 0 -and -not $r.Out) "no cache, no notice, no request:`n$($r.Out)"
  Check (-not (Test-Path $cache)) '-Notice alone writes nothing'
  $r = Upd $N @('-StartRefresh', '-WaitRefresh')
  $c = ReadJson $cache
  Check ($r.Rc -eq 0 -and $c.ok -and $c.stable.version -eq '0.4.3' -and $c.prerelease.version -eq '0.4.5-rc.1' -and $c.checked -gt 0) "the refresh caches the newest stable and pre-release:`n$($r.Out)`n$([IO.File]::ReadAllText($cache))"
  $r = Upd $N @('-Notice')
  Check ($r.Out -eq 'Brilliance 0.4.3 is available: serve.ps1 -Update') "the notice names the stable release only:`n$($r.Out)"
  $r = Run "$N\serve.ps1" @('alpha', '-Cpu', '-WhatIf')
  Check (Has $r.Out 'Brilliance 0.4.3 is available: serve.ps1 -Update') "serve.ps1 prints it at a start:`n$($r.Out)"
  WriteText "$N\user\settings.json" '{"schema":1,"update_channel":"prerelease"}'
  $r = Upd $N @('-Notice')
  Check ($r.Out -eq 'Brilliance 0.4.5-rc.1 (pre-release) is available: serve.ps1 -Update') "on the pre-release channel it names the pre-release:`n$($r.Out)"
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
  Check ($r.Rc -eq 0 -and (Has $r.Out 'update: package Brilliance-0.5.0-abcdef1-win64.zip') -and -not (Has $r.Out 'gfx1200-preview.zip')) "the normal install never takes the variant's asset:`n$($r.Out)"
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
  Check ($r.Rc -eq 0 -and (Has $r.Out 'Brilliance 0.4.6 -> 2026.12.13') -and (Has $r.Out 'update: package Brilliance-2026.12.13-abcdef1-win64.zip')) "0.4.6 is offered 2026.12.13:`n$($r.Out)"
  $dc = Join-Path $env:LOCALAPPDATA 'Brilliance\update-check.json'
  if (Test-Path -LiteralPath $dc) { [IO.File]::Delete($dc) }
  $r = Upd $D @('-StartRefresh', '-WaitRefresh')
  Check ($r.Rc -eq 0 -and (ReadJson $dc).stable.version -eq '2026.12.13' -and (ReadJson $dc).prerelease.version -eq '2026.12.13') "the refresh caches 2026.12.13 as the newest stable and pre-release-channel release:`n$($r.Out)`n$([IO.File]::ReadAllText($dc))"
  $r = Upd $D @('-Notice')
  Check ($r.Out -eq 'Brilliance 2026.12.13 is available: serve.ps1 -Update') "the notice names 2026.12.13:`n$($r.Out)"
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
        @('share\radiance-q4g\kernels\q4g_kernels.dll', 'change'),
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
