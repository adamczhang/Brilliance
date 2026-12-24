#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: libexec\hfget.ps1 and serve.ps1 -Fetch against a stand-in hub on loopback -- the plan
  printed before a transfer, a fresh destination, a warm cache that transfers nothing, a transfer
  cut short and resumed (by the next run, and by each try within a run, from the byte it reached),
  a repo of several containers that needs a choice, a gated repo fetched with HF_TOKEN (also under
  a console in code page 65001), a file to be replaced that another process holds, the free space
  of a destination behind a junction, and the verified file served without an edit to the profile.
  No card, no network beyond 127.0.0.1, fixture bytes only.
.DESCRIPTION
  ctest runs it (win\tests\CMakeLists.txt) with the radiance.exe of the build tree:
    powershell -File win\tests\fetch_launch_test.ps1 -Exe build-win\hip\bin\radiance.exe
  The hub is win\tests\hub_stub.py (Python's standard library); with no Python the test is skipped
  (exit 77). radiance runs only as --check. Exit 0 when every check holds, 1 otherwise.
#>
param([Parameter(Mandatory)][string]$Exe)
$ErrorActionPreference = 'Stop'
$win = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$serve = Join-Path $win 'serve.ps1'
$hfget = Join-Path $win 'libexec\hfget.ps1'
$Exe = (Resolve-Path -LiteralPath $Exe).Path
$py = Get-Command python.exe -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $py) { Write-Host 'fetch_launch_test: no python.exe for the stand-in hub; skipped'; exit 77 }
$script:failed = 0
$script:checks = 0
function Check([bool]$ok, [string]$what) {
  $script:checks++
  if (-not $ok) { $script:failed++; Write-Host "  FAIL $what" }
}
function Has([string]$text, [string]$part) { return $text.Contains($part) }

$tmp = Join-Path ([IO.Path]::GetTempPath()) ("brl-fetch-launch-test-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory $tmp | Out-Null
$hubProc = $null
$saved = @{}
foreach ($k in @('HF_ENDPOINT', 'HF_TOKEN', 'BRILLIANCE_HF_CACHE', 'HIP_VISIBLE_DEVICES', 'BRILLIANCE_SERVE_TEST_DEVICES', 'BRILLIANCE_MODEL_DRAFT',
                'BRILLIANCE_FETCH_STATE', 'BRILLIANCE_FETCH_GATE', 'BRILLIANCE_DESKTOP_FETCH_PLAN')) { $saved[$k] = [Environment]::GetEnvironmentVariable($k) }
$env:BRILLIANCE_FETCH_STATE = $null
$env:BRILLIANCE_FETCH_GATE = $null
$env:BRILLIANCE_DESKTOP_FETCH_PLAN = $null
function Start-Hub([int]$drop = 0, [string]$token = '', [string]$commit = '', [double]$chunkDelay = 0) {
  foreach ($f in @('port', 'log')) { Remove-Item -LiteralPath (Join-Path $tmp $f) -ErrorAction SilentlyContinue }
  $hubArgs = @('-I', "`"$(Join-Path $PSScriptRoot 'hub_stub.py')`"", '--root', "`"$(Join-Path $tmp 'hub')`"",
    '--port-file', "`"$(Join-Path $tmp 'port')`"", '--log', "`"$(Join-Path $tmp 'log')`"", '--drop', "$drop")
  if ($token) { $hubArgs += @('--token', $token) }
  if ($commit) { $hubArgs += @('--commit', $commit) }
  if ($chunkDelay) { $hubArgs += @('--chunk-delay', $chunkDelay.ToString([Globalization.CultureInfo]::InvariantCulture)) }
  $script:hubProc = Start-Process -FilePath $py.Source -WindowStyle Hidden -PassThru -ArgumentList $hubArgs
  # Up to 60 s for the hub's port file (a Python start beside other work can take seconds); it is
  # usually there at once, and the loop ends then.
  for ($i = 0; $i -lt 600 -and -not (Test-Path -LiteralPath (Join-Path $tmp 'port')); $i++) { Start-Sleep -Milliseconds 100 }
  $port = [IO.File]::ReadAllText((Join-Path $tmp 'port')).Trim()
  $env:HF_ENDPOINT = "http://127.0.0.1:$port"
}
function Stop-Hub { if ($script:hubProc -and -not $script:hubProc.HasExited) { Stop-Process -Id $script:hubProc.Id -Force; $script:hubProc.WaitForExit(5000) | Out-Null } }
function HubLog { $p = Join-Path $tmp 'log'; if (Test-Path -LiteralPath $p) { [IO.File]::ReadAllText($p) } else { '' } }
function Transfers([string]$file) { @((HubLog) -split "`n" | Where-Object { $_ -match "^GET /\S+/resolve/\S+/$([regex]::Escape($file)) " }).Count }
# The Range of each transfer of a file since the hub started, in order ('-' for none), comma-joined.
function Ranges([string]$file) { @((HubLog) -split "`n" | Where-Object { $_ -match "^GET /\S+/resolve/\S+/$([regex]::Escape($file)) " } | ForEach-Object { ($_.Trim() -split ' ')[2] }) -join ',' }
function Run([string]$script, [string[]]$a) {
  $ErrorActionPreference = 'Continue'
  $o = & powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $script @a 2>&1 | ForEach-Object { "$_" }
  $rc = $LASTEXITCODE
  $ErrorActionPreference = 'Stop'
  return [pscustomobject]@{ Out = ($o -join "`n"); Rc = $rc }
}
function Sha([string]$p) { (Get-FileHash -Algorithm SHA256 -LiteralPath $p).Hash.ToLowerInvariant() }
function Capture-Bytes([string]$script, [string[]]$argsToPass) {
  $out = Join-Path $tmp 'raw-stdout'
  $err = Join-Path $tmp 'raw-stderr'
  $argv = @('-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File') +
          @(@($script) + $argsToPass | ForEach-Object { "`"$_`"" })
  $proc = Start-Process powershell.exe -ArgumentList $argv -WindowStyle Hidden -PassThru -Wait `
    -RedirectStandardOutput $out -RedirectStandardError $err
  return @{
    Rc = $proc.ExitCode
    Out = [Convert]::ToBase64String([IO.File]::ReadAllBytes($out))
    Err = [Convert]::ToBase64String([IO.File]::ReadAllBytes($err))
  }
}

try {
  # The hub's repos: one container (1 MiB), and a ladder of two beside a README.
  $rng = New-Object Random 11
  foreach ($f in @(@('brl-test\one\m.rad', 1048576), @('brl-test\multi\small.rad', 65536), @('brl-test\multi\big.rad', 131072), @('brl-test\multi\README.md', 100))) {
    $p = Join-Path (Join-Path $tmp 'hub') $f[0]
    [void][IO.Directory]::CreateDirectory((Split-Path -Parent $p))
    $b = New-Object byte[] $f[1]; $rng.NextBytes($b); [IO.File]::WriteAllBytes($p, $b)
  }
  $src = Join-Path $tmp 'hub\brl-test\one\m.rad'
  $commit = '0123456789abcdef0123456789abcdef01234567'
  Start-Hub

  # ======================================================================= the plan, and -Plan
  $dest = Join-Path $tmp 'dest one'
  $r = Run $hfget @('brl-test/one', $dest, 'main', 'm.rad', '-Plan')
  Check ($r.Rc -eq 0) "-Plan exits 0:`n$($r.Out)"
  Check ((Has $r.Out "revision main, commit $commit") -and (Has $r.Out "hfget: to      $dest") -and (Has $r.Out 'm.rad  1,048,576 bytes, to fetch')) "the plan names the commit, the destination and the bytes:`n$($r.Out)"
  Check (-not (Test-Path -LiteralPath $dest) -and (Transfers 'm.rad') -eq 0) "-Plan creates and transfers nothing"
  if ($env:BRL_TEST_BASE_HFGET) {
    $argsToPlan = @('brl-test/one', $dest, 'main', 'm.rad', '-Plan')
    $previousPlan = Capture-Bytes $env:BRL_TEST_BASE_HFGET $argsToPlan
    $currentPlan = Capture-Bytes $hfget $argsToPlan
    Check ($previousPlan.Rc -eq $currentPlan.Rc -and $previousPlan.Out -ceq $currentPlan.Out -and
           $previousPlan.Err -ceq $currentPlan.Err) 'control files unset: CLI plan streams are byte-for-byte identical'
  }

  # ======================================================================= a fresh destination
  $r = Run $hfget @('brl-test/one', $dest, 'main', 'm.rad')
  $o = $r.Out
  Check ($r.Rc -eq 0) "a fresh fetch exits 0:`n$o"
  Check ($o.IndexOf('1,048,576 bytes, to fetch') -ge 0 -and $o.IndexOf('1,048,576 bytes, to fetch') -lt $o.IndexOf('  > m.rad')) "the plan comes before the transfer:`n$o"
  Check ((Sha (Join-Path $dest 'm.rad')) -eq (Sha $src)) "the file arrived whole"
  Check ((Test-Path -LiteralPath (Join-Path $dest '.hfget-manifest-m.rad')) -and (Has $o "hfget: verified $(Join-Path $dest 'm.rad')")) "it is verified and recorded:`n$o"
  Check ((HubLog) -match "GET /brl-test/one/resolve/$commit/m.rad") "the file is read at the commit the plan named"

  # ======================================================================= a warm cache
  $before = Transfers 'm.rad'
  $r = Run $hfget @('brl-test/one', $dest, 'main', 'm.rad')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'kept (already whole)') -and (Has $r.Out '0 bytes (0.00 GiB) to fetch')) "a warm cache keeps the file:`n$($r.Out)"
  Check ((Transfers 'm.rad') -eq $before) "a warm cache transfers nothing"

  # ======================================================================= a transfer cut short
  # Every response for the first six (one try and five more) stops half way; the run ends incomplete
  # with a partial file, and the next run resumes from where it stopped. Each try within the run
  # resumes too: it asks for the bytes after those it has, never byte 0 again (curl's own --retry
  # did, 2026-11-20). Half of what was asked arrives each time: 512 KiB, then 256, 128, 64, 32, 16.
  Stop-Hub; Start-Hub 6
  $cut = Join-Path $tmp 'dest cut'
  $r = Run $hfget @('brl-test/one', $cut, 'main', 'm.rad')
  $part = Join-Path $cut 'm.rad'
  $len = if (Test-Path -LiteralPath $part) { (Get-Item -LiteralPath $part).Length } else { -1 }
  Check ($r.Rc -ne 0 -and $r.Rc -ne 3 -and (Has $r.Out 'incomplete -- re-run to resume')) "a cut transfer fails as incomplete:`n$($r.Out)"
  Check ($len -gt 0 -and $len -lt 1048576 -and -not (Test-Path -LiteralPath (Join-Path $cut '.hfget-manifest-m.rad'))) "a partial file and no manifest ($len bytes)"
  $rs = Ranges 'm.rad'
  Check ($rs -eq '-,bytes=524288-,bytes=786432-,bytes=917504-,bytes=983040-,bytes=1015808-' -and $len -eq 1032192) "each try in the run resumed where the one before stopped ($len bytes):`n$rs"
  Check ((Has $r.Out 'm.rad: curl exit 18 at byte 524288 of 1048576; try 2 of 6 resumes there') -and (Has $r.Out 'try 6 of 6')) "each new try is announced with its byte:`n$($r.Out)"
  $r = Run $hfget @('brl-test/one', $cut, 'main', 'm.rad')
  Check ($r.Rc -eq 0 -and (Has $r.Out "to resume at byte $len") -and (Has $r.Out "resuming at $len of 1048576")) "the next run resumes:`n$($r.Out)"
  Check ((HubLog) -match "resolve/$commit/m.rad bytes=$len-") "it asked for the rest only (Range bytes=$len-)"
  Check ((Sha $part) -eq (Sha $src) -and (Test-Path -LiteralPath (Join-Path $cut '.hfget-manifest-m.rad'))) "the resumed file is whole and verified"

  # ======================================================================= app progress and cancellation
  # 8 KiB a chunk 70 ms apart: the 1 MiB file takes about 9 s, so the cancel below lands mid-transfer
  # even when this machine is slow to start the second curl (35 ms, about 4.5 s, left too little).
  Stop-Hub; Start-Hub 0 '' '' 0.07
  $cancelled = Join-Path $tmp 'dest cancelled'
  $env:BRILLIANCE_FETCH_STATE = Join-Path $tmp 'ui-progress.json'
  $env:BRILLIANCE_FETCH_GATE = Join-Path $tmp 'ui-launch-gate'
  $downloadArgs = @('-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', "`"$hfget`"",
                    'brl-test/one', "`"$cancelled`"", 'main', 'm.rad')
  $controlledOut = Join-Path $tmp 'controlled-stdout'
  $controlledErr = Join-Path $tmp 'controlled-stderr'
  $download = Start-Process powershell.exe -ArgumentList $downloadArgs -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput $controlledOut -RedirectStandardError $controlledErr
  # Keep the process handle open so Windows retains the exit code after it exits.
  [void]$download.Handle
  $sample = $null
  $deadline = [DateTime]::UtcNow.AddSeconds(60)
  do {
    if (Test-Path -LiteralPath $env:BRILLIANCE_FETCH_STATE) {
      try { $sample = ConvertFrom-Json ([IO.File]::ReadAllText($env:BRILLIANCE_FETCH_STATE)) } catch [IO.IOException] { }
    }
    if ($sample -and $sample.rate -gt 0) { break }
    Start-Sleep -Milliseconds 100
  } while (-not $download.HasExited -and [DateTime]::UtcNow -lt $deadline)
  Check ($sample -and $sample.phase -eq 'transferring' -and $sample.bytes -gt 0 -and
         $sample.bytes -lt $sample.total -and $sample.total -eq 1048576 -and $sample.rate -gt 0 -and
         $null -ne $sample.eta) 'controlled transfer publishes bytes, rate and ETA while active'
  $otherFile = Join-Path $tmp 'other-transfer'
  $otherArgs = @('-fsSL', '-o', "`"$otherFile`"", "$env:HF_ENDPOINT/brl-test/one/resolve/main/m.rad")
  $other = Start-Process (Join-Path $env:SystemRoot 'System32/curl.exe') -ArgumentList $otherArgs -PassThru -WindowStyle Hidden
  [IO.File]::WriteAllText($env:BRILLIANCE_FETCH_GATE, '')
  $exited = $download.WaitForExit(7000)
  Check ($exited -and $download.ExitCode -eq 130) "control file cancels the owned fetcher promptly (exit $($download.ExitCode)):`n$([IO.File]::ReadAllText($controlledErr))"
  $sample = ConvertFrom-Json ([IO.File]::ReadAllText($env:BRILLIANCE_FETCH_STATE))
  Check ($sample.phase -eq 'cancelled') 'the cancelled phase is reported'
  $partial = Join-Path $cancelled 'm.rad'
  $length = (Get-Item -LiteralPath $partial).Length
  Check ($length -gt 0 -and $length -lt 1048576 -and
         (Test-Path -LiteralPath (Join-Path $cancelled '.hfget-partial-m.rad')) -and
         -not (Test-Path -LiteralPath (Join-Path $cancelled '.hfget-manifest-m.rad'))) 'cancel leaves a resumable partial and its ledger'
  Check ($other.WaitForExit(60000) -and $other.ExitCode -eq 0 -and (Sha $otherFile) -eq (Sha $src)) 'cancel does not stop a different curl transfer'
  $env:BRILLIANCE_FETCH_GATE = $null
  $env:BRILLIANCE_FETCH_STATE = $null
  $r = Run $hfget @('brl-test/one', $cancelled, 'main', 'm.rad')
  Check ($r.Rc -eq 0 -and (Ranges 'm.rad').EndsWith("bytes=$length-") -and (Sha $partial) -eq (Sha $src)) 'later fetch resumes the cancelled transfer'

  # ======================================================================= cut twice, one run
  # Two cuts and tries left: the same run finishes the file, each try from where the last stopped,
  # so the hub sends the file's bytes once in all (512 KiB + 256 KiB + 256 KiB).
  Stop-Hub; Start-Hub 2
  $twice = Join-Path $tmp 'dest twice'
  $r = Run $hfget @('brl-test/one', $twice, 'main', 'm.rad')
  Check ($r.Rc -eq 0 -and (Has $r.Out "hfget: verified $(Join-Path $twice 'm.rad')")) "two cuts within tries: one run completes:`n$($r.Out)"
  $rs = Ranges 'm.rad'
  Check ($rs -eq '-,bytes=524288-,bytes=786432-') "the second and third tries resumed (no byte 0 again):`n$rs"
  Check ((Sha (Join-Path $twice 'm.rad')) -eq (Sha $src)) "the file resumed within the run is whole"
  Stop-Hub; Start-Hub

  # ======================================================================= several containers
  $md = Join-Path $tmp 'dest multi'
  $r = Run $hfget @('brl-test/multi', $md, 'main')
  Check ($r.Rc -eq 4 -and (Has $r.Out 'holds 2 containers; name the one to fetch') -and (Has $r.Out 'small.rad') -and (Has $r.Out '131,072 bytes')) "a repo of two containers needs a choice:`n$($r.Out)"
  Check (-not (Test-Path -LiteralPath $md) -and (Transfers 'small.rad') -eq 0 -and (Transfers 'big.rad') -eq 0) "nothing was created or transferred"
  $r = Run $hfget @('brl-test/multi', $md, 'main', 'small.rad')
  Check ($r.Rc -eq 0 -and (Test-Path -LiteralPath (Join-Path $md 'small.rad')) -and -not (Test-Path -LiteralPath (Join-Path $md 'big.rad'))) "the chosen one alone is fetched:`n$($r.Out)"

  # ======================================================================= a gated repo, HF_TOKEN
  # The hub answers only with the token. curl reads it from a config on its stdin (-K -), never its
  # command line, and rejects a config a byte-order mark precedes. Under a console in code page
  # 65001, Windows PowerShell's Process.Start writes one into the pipe unless hfget makes the
  # console's input encoding plain first (0.4.0 also reached a private field by reflection for it,
  # which antivirus heuristics flag: issue #7).
  $tok = 'hf_brlTestToken0123456789'
  Stop-Hub; Start-Hub 0 $tok
  $env:HF_TOKEN = $null
  $gd = Join-Path $tmp 'dest gated'
  $r = Run $hfget @('brl-test/one', $gd, 'main', 'm.rad')
  Check ($r.Rc -eq 3 -and (Has $r.Out 'a gated or private repo needs HF_TOKEN')) "a gated repo without HF_TOKEN is refused, nothing changed:`n$($r.Out)"
  $env:HF_TOKEN = $tok
  $r = Run $hfget @('brl-test/one', $gd, 'main', 'm.rad')
  Check ($r.Rc -eq 0 -and (Sha (Join-Path $gd 'm.rad')) -eq (Sha $src)) "a gated repo with HF_TOKEN: fetched and verified:`n$($r.Out)"
  Check ((HubLog) -match "GET /brl-test/one/resolve/$commit/m.rad - ok" -and -not ((HubLog) -match ' bad')) "curl sent the token (from its stdin config):`n$(HubLog)"
  $keepEnc = [Console]::InputEncoding
  $bom = $false
  try { [Console]::InputEncoding = New-Object System.Text.UTF8Encoding($true); $bom = $true } catch { }
  if ($bom) {
    try {
      $gd65001 = Join-Path $tmp 'dest gated 65001'
      $r = Run $hfget @('brl-test/one', $gd65001, 'main', 'm.rad')
      Check ($r.Rc -eq 0 -and (Sha (Join-Path $gd65001 'm.rad')) -eq (Sha $src) -and -not ((HubLog) -match ' bad')) "a gated repo under code page 65001: no byte-order mark reaches curl:`n$($r.Out)"
    } finally { [Console]::InputEncoding = $keepEnc }
  } else { Write-Host '  (no console to set code page 65001 on: that case is skipped)' }
  # Radiance 2.12.1's hfget.sh hardening, in its Windows twin: a token that would end curl's config line,
  # and a repo or revision that is not the hub's own characters, are refused before the hub is asked.
  $env:HF_TOKEN = $tok + '"'
  $r = Run $hfget @('brl-test/one', (Join-Path $tmp 'dest refused'), 'main', 'm.rad')
  Check ($r.Rc -eq 2 -and (Has $r.Out 'HF_TOKEN contains invalid characters') -and -not (Has $r.Out $tok)) "a token holding a quote is refused, and not printed:`n$($r.Out)"
  $env:HF_TOKEN = $null
  Stop-Hub; Start-Hub
  foreach ($bad in @(@('brl-test', 'main', 'repo-id'), @('brl-test/../one', 'main', 'repo-id'), @('brl-test/one?x', 'main', 'repo-id'),
                     @('brl-test/one', '../main', 'revision'), @('brl-test/one', 'main?x', 'revision'), @('brl-test/one', '/main', 'revision'))) {
    $r = Run $hfget @($bad[0], (Join-Path $tmp 'dest refused'), $bad[1], 'm.rad')
    Check ($r.Rc -eq 2 -and (Has $r.Out "invalid $($bad[2])")) "$($bad[0]) @ $($bad[1]) is refused:`n$($r.Out)"
  }
  Check (-not (HubLog) -and -not (Test-Path -LiteralPath (Join-Path $tmp 'dest refused'))) "the refusals asked the hub for nothing and created nothing:`n$(HubLog)"
  # A symbolic link where the file goes is not written through (it needs Developer Mode or elevation).
  $ld = Join-Path $tmp 'dest linked'
  [void][IO.Directory]::CreateDirectory($ld)
  $victim = Join-Path $tmp 'linked-to'
  $made = $true
  try { New-Item -ItemType SymbolicLink -Path (Join-Path $ld 'm.rad') -Target $victim -ErrorAction Stop | Out-Null } catch { $made = $false }
  if ($made) {
    $r = Run $hfget @('brl-test/one', $ld, 'main', 'm.rad')
    Check ($r.Rc -eq 1 -and (Has $r.Out 'refusing to write through symlink') -and -not (Test-Path -LiteralPath $victim)) "a symbolic link is not written through:`n$($r.Out)"
  } else { Write-Host '  (no right to create a symbolic link: that case is skipped)' }

  # ======================================================================= a file another process holds
  # A file changed upstream is fetched again whole, but not while another process holds the local
  # copy without FILE_SHARE_DELETE (an engine serving it): exit 3, nothing changed, the manifest
  # still vouching for the old copy. Released, it is replaced.
  $uh = Join-Path $tmp 'hub\brl-test\inuse\u.rad'
  [void][IO.Directory]::CreateDirectory((Split-Path -Parent $uh))
  $b = New-Object byte[] 70000; $rng.NextBytes($b); [IO.File]::WriteAllBytes($uh, $b)
  $ud = Join-Path $tmp 'dest inuse'
  $r = Run $hfget @('brl-test/inuse', $ud, 'main', 'u.rad')
  Check ($r.Rc -eq 0) "in use: the first copy is fetched:`n$($r.Out)"
  $old = Sha (Join-Path $ud 'u.rad')
  $rng.NextBytes($b); [IO.File]::WriteAllBytes($uh, $b)
  $held = [IO.File]::Open((Join-Path $ud 'u.rad'), 'Open', 'Read', 'Read')
  try { $r = Run $hfget @('brl-test/inuse', $ud, 'main', 'u.rad') } finally { $held.Dispose() }
  Check ($r.Rc -eq 3 -and (Has $r.Out 'another process has it open; nothing was changed') -and (Sha (Join-Path $ud 'u.rad')) -eq $old -and
         (Test-Path -LiteralPath (Join-Path $ud '.hfget-manifest-u.rad'))) "in use: a held file to be replaced stops the run, nothing changed:`n$($r.Out)"
  $r = Run $hfget @('brl-test/inuse', $ud, 'main', 'u.rad')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'changed upstream') -and (Sha (Join-Path $ud 'u.rad')) -eq (Sha $uh)) "in use: released, the changed file is fetched again whole:`n$($r.Out)"

  # ======================================================================= free space behind a junction
  # The destination's free space is the volume the bytes land on, found through junctions (a store's
  # D:\models\hf\<owner>\<repo> is often one to C:) with no Win32 call (issue #7). Here the junction
  # stays on the temp volume, so this checks the walk through it, not a second volume.
  $real = Join-Path $tmp 'real store'
  [void][IO.Directory]::CreateDirectory($real)
  $link = Join-Path $tmp 'linked store'
  & cmd.exe /c mklink /J "$link" "$real" | Out-Null
  $r = Run $hfget @('brl-test/one', (Join-Path $link 'a\b'), 'main', 'm.rad', '-Plan')
  $want = (New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($real))).AvailableFreeSpace / 1GB
  $said = if ($r.Out -match 'hfget: ([\d,.]+) GiB free on the destination volume') { [double]($Matches[1] -replace ',', '') } else { -1 }
  Check ($r.Rc -eq 0 -and [Math]::Abs($said - $want) -lt 1 -and -not (Has $r.Out 'cannot be measured')) "free space behind a junction is its target volume's ($said GiB, $([Math]::Round($want, 1)) expected):`n$($r.Out)"
  Check (-not (Test-Path -LiteralPath (Join-Path $real 'a'))) "-Plan behind a junction creates nothing"
  & cmd.exe /c rmdir "$link" | Out-Null

  # ======================================================================= a split container
  # Brilliance (2026-12-06): a container over the Hub's 50 GB limit ships as s.rad.part-NN with a
  # SHA256SUMS covering the parts and the joined file (the dad-vibes repos). The parts are fetched,
  # each checked against SHA256SUMS, joined in order, the join checked, and the parts deleted; a
  # second run keeps the joined file and transfers nothing. Three parts of 128, 128 and 37 KiB here.
  $whole = New-Object byte[] 300000; $rng.NextBytes($whole)
  $sha = [System.Security.Cryptography.SHA256]::Create()
  function Hex([byte[]]$b) { [BitConverter]::ToString($sha.ComputeHash($b)).Replace('-', '').ToLowerInvariant() }
  $cuts = @(@(0, 131072), @(131072, 131072), @(262144, 37856))
  foreach ($repo in @('split', 'splitbad', 'splitgap', 'nosums')) {
    $d = Join-Path $tmp "hub\brl-test\$repo"
    [void][IO.Directory]::CreateDirectory($d)
    $sums = @()
    for ($i = 0; $i -lt 3; $i++) {
      if ($repo -eq 'splitgap' -and $i -eq 1) { continue }
      $b = New-Object byte[] $cuts[$i][1]
      [Array]::Copy($whole, $cuts[$i][0], $b, 0, $cuts[$i][1])
      $n = 's.rad.part-{0:D2}' -f $i
      [IO.File]::WriteAllBytes((Join-Path $d $n), $b)
      $sums += "$(Hex $b)  $n"
    }
    $sums += $(if ($repo -eq 'splitbad') { "$('0' * 64)  s.rad" } else { "$(Hex $whole)  s.rad" })
    if ($repo -ne 'nosums') { [IO.File]::WriteAllText((Join-Path $d 'SHA256SUMS'), (($sums -join "`n") + "`n")) }
    [IO.File]::WriteAllText((Join-Path $d 'README.md'), "a split test repo`n")
  }
  $wantSha = Hex $whole
  $sd = Join-Path $tmp 'dest split'
  $r = Run $hfget @('brl-test/split', $sd, 'main', 's.rad', '-Plan')
  Check ($r.Rc -eq 0 -and (Has $r.Out 's.rad: 3 parts, joined after the fetch') -and (Has $r.Out 'and 300,000 bytes') -and -not (Test-Path -LiteralPath $sd)) "split, -Plan: the join is planned, nothing created:`n$($r.Out)"
  $r = Run $hfget @('brl-test/split', $sd, 'main', 's.rad')
  $joined = Join-Path $sd 's.rad'
  Check ($r.Rc -eq 0 -and (Test-Path -LiteralPath $joined) -and (Sha $joined) -eq $wantSha) "split: the parts are joined into the whole file:`n$($r.Out)"
  Check ((Has $r.Out 'verified the join') -and (Has $r.Out "hfget: verified $joined") -and (Test-Path -LiteralPath (Join-Path $sd '.hfget-joined-s.rad'))) "split: the join is verified and recorded:`n$($r.Out)"
  Check (-not @(Get-ChildItem -LiteralPath $sd -Filter 's.rad.part-*').Count -and (Has $r.Out 'deleted the 3 parts')) "split: the parts are deleted after the join"
  $before = Transfers 's.rad.part-00'
  $r = Run $hfget @('brl-test/split', $sd, 'main', 's.rad')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'joined into s.rad and verified by an earlier run') -and (Has $r.Out '0 bytes (0.00 GiB) to fetch') -and (Transfers 's.rad.part-00') -eq $before -and (Sha $joined) -eq $wantSha) "split, again: the joined file is kept, nothing transferred:`n$($r.Out)"
  $sw = Join-Path $tmp 'dest split whole'
  $r = Run $hfget @('brl-test/split', $sw, 'main')
  Check ($r.Rc -eq 0 -and (Sha (Join-Path $sw 's.rad')) -eq $wantSha -and (Test-Path -LiteralPath (Join-Path $sw 'README.md'))) "split, the whole repo: one container, joined:`n$($r.Out)"
  $sk = Join-Path $tmp 'dest split keep'
  $r = Run $hfget @('brl-test/split', $sk, 'main', 's.rad', '-KeepParts')
  Check ($r.Rc -eq 0 -and (Sha (Join-Path $sk 's.rad')) -eq $wantSha -and @(Get-ChildItem -LiteralPath $sk -Filter 's.rad.part-*').Count -eq 3) "split, -KeepParts: joined, and the parts kept:`n$($r.Out)"
  $sb = Join-Path $tmp 'dest split bad'
  $r = Run $hfget @('brl-test/splitbad', $sb, 'main', 's.rad')
  Check ($r.Rc -ne 0 -and $r.Rc -ne 3 -and (Has $r.Out 'the parts are kept') -and -not (Test-Path -LiteralPath (Join-Path $sb 's.rad')) -and -not (Test-Path -LiteralPath (Join-Path $sb 's.rad.joining')) -and
         @(Get-ChildItem -LiteralPath $sb -Filter 's.rad.part-*').Count -eq 3 -and -not (Test-Path -LiteralPath (Join-Path $sb '.hfget-manifest-s.rad'))) "split, a join SHA256SUMS disagrees with: fails, no joined file, the parts kept:`n$($r.Out)"
  $r = Run $hfget @('brl-test/splitgap', (Join-Path $tmp 'dest gap'), 'main', 's.rad')
  Check ($r.Rc -eq 1 -and (Has $r.Out 'with a gap or a repeat at part 1') -and -not ((HubLog) -match 'GET /brl-test/splitgap/resolve/')) "split with a gap: the listing is refused:`n$($r.Out)"
  $r = Run $hfget @('brl-test/nosums', (Join-Path $tmp 'dest nosums'), 'main', 's.rad')
  Check ($r.Rc -eq 1 -and (Has $r.Out 'no SHA256SUMS beside them')) "split without SHA256SUMS: the listing is refused:`n$($r.Out)"

  # ======================================================================= serve.ps1 -Fetch
  $env:BRILLIANCE_SERVE_TEST_DEVICES = '0:33:1,1:6:0,2:3:0,3:9:0,4:32:0'
  $env:HIP_VISIBLE_DEVICES = $null
  $profile = Join-Path $tmp 'one.yaml'
  [IO.File]::WriteAllText($profile, "# a test profile`n# brilliance-fetch: brl-test/one main m.rad`nserver:`n  port: 18391`nmodels:`n  a:`n    model: C:/nowhere/m.rad`n")
  $store = Join-Path $tmp 'store'
  $served = Join-Path $store 'brl-test\one\m.rad'
  $r = Run $serve @($profile, '-Fetch', '-ModelDir', $store, '-Cpu', '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out '-Plan: nothing was fetched or changed') -and (Has $r.Out 'model a: model from environment (BRILLIANCE_MODEL_PATH)')) "-Fetch -WhatIf shows the plan and the path it would serve:`n$($r.Out)"
  Check (-not (Test-Path -LiteralPath $store)) "-Fetch -WhatIf creates nothing"
  $r = Run $serve @($profile, '-Fetch', '-ModelDir', $store, '-Cpu', '-Check', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "model a = $served, tp 1")) "-Fetch fetches, and radiance reads the verified file:`n$($r.Out)"
  Check ((Sha $served) -eq (Sha $src)) "the served file is the hub's"
  Check (([IO.File]::ReadAllText($profile)).Contains('model: C:/nowhere/m.rad')) "the profile is not edited"
  $env:BRILLIANCE_FETCH_GATE = Join-Path $tmp 'ui-launch-gate'
  try {
    $r = Run $serve @($profile, '-Model', $served, '-Cpu', '-NoPrompt', '-Exe', $Exe)
    Check ($r.Rc -eq 130 -and (Has $r.Out 'download cancelled before Radiance started') -and
           -not (Has $r.Out 'listening on')) "a cancellation that owns the launch gate refuses startup:`n$($r.Out)"
  } finally { $env:BRILLIANCE_FETCH_GATE = $null }
  $before = Transfers 'm.rad'
  $r = Run $serve @($profile, '-Fetch', '-ModelDir', $store, '-Cpu', '-Check', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out 'kept (already whole)') -and (Transfers 'm.rad') -eq $before) "a second -Fetch transfers nothing:`n$($r.Out)"
  # BRILLIANCE_HF_CACHE is the store without -ModelDir, as for radiance's own fetch
  $env:BRILLIANCE_HF_CACHE = $store
  $r = Run $serve @($profile, '-Fetch', '-Cpu', '-Check', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "model a = $served, tp 1")) "the store is BRILLIANCE_HF_CACHE by default:`n$($r.Out)"
  # no hub: the copy a complete fetch left is served, and said so
  Stop-Hub
  $r = Run $serve @($profile, '-Fetch', '-Cpu', '-Check', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out 'serving the copy a complete fetch left') -and (Has $r.Out "model a = $served, tp 1")) "no hub: the verified copy is served:`n$($r.Out)"
  $r = Run $serve @($profile, '-Fetch', '-ModelDir', (Join-Path $tmp 'empty store'), '-Cpu', '-Check', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out 'did not complete')) "no hub and no copy: refused:`n$($r.Out)"
  $env:BRILLIANCE_HF_CACHE = $null
  Start-Hub
  # a profile naming a repo of several containers and no file
  $multi = Join-Path $tmp 'multi.yaml'
  [IO.File]::WriteAllText($multi, "# brilliance-fetch: brl-test/multi main`nmodels:`n  a:`n    model: C:/nowhere/m.rad`n")
  $r = Run $serve @($multi, '-Fetch', '-ModelDir', $store, '-Cpu', '-Check', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out 'holds several containers') -and -not (Test-Path -LiteralPath (Join-Path $store 'brl-test\multi'))) "-Fetch of an ambiguous repo is refused before a transfer:`n$($r.Out)"
  $r = Run $serve @($profile, '-Fetch', '-Model', $served, '-WhatIf', '-Exe', $Exe)
  # -Fetch with -Model (plugload-2612): the model given is served and only the companions declared beside it
  # are fetched (this profile declares none), so the profile's model is not planned.
  Check ($r.Rc -eq 0 -and (Has $r.Out "-Fetch with -Model: the model is $served") -and (Has $r.Out "BRILLIANCE_MODEL_PATH=$served") -and
         -not (Has $r.Out 'to fetch')) "-Fetch with -Model serves the model given and fetches no model:`n$($r.Out)"
  # A split container served by -Fetch: the profile names the joined file.
  $splitProfile = Join-Path $tmp 'split.yaml'
  [IO.File]::WriteAllText($splitProfile, "# brilliance-fetch: brl-test/split main s.rad`nserver:`n  port: 18392`nmodels:`n  a:`n    model: C:/nowhere/s.rad`n")
  $splitServed = Join-Path $store 'brl-test\split\s.rad'
  $r = Run $serve @($splitProfile, '-Fetch', '-ModelDir', $store, '-Cpu', '-Check', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "model a = $splitServed, tp 1") -and (Sha $splitServed) -eq $wantSha) "-Fetch of a split container serves the joined file:`n$($r.Out)"
  $r = Run $serve @($splitProfile, '-KeepParts', '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out '-KeepParts keeps the parts -Fetch joins')) "-KeepParts without -Fetch is refused:`n$($r.Out)"

  # ======================================================================= the drafter (THE DRAFTER)
  # A model whose draft-model: file is missing: warned about (what, the entry's notes, the download
  # and its size), then, in a console, asked (BRILLIANCE_SERVE_TEST_INTERACTIVE=1 reads the answer
  # from the redirected input); with no console, served without speculation. A yes fetches it through
  # the -Fetch fetcher and serves the verified file; -Fetch fetches it with the model; a copy a
  # complete fetch left is served later without asking. BRILLIANCE_SERVE_TEST_NO_START=1 stands in for
  # a start: everything is decided, then printed as -WhatIf does, with radiance's own reading.
  $dh = Join-Path $tmp 'hub\brl-test\draft\d.rad'
  [void][IO.Directory]::CreateDirectory((Split-Path -Parent $dh))
  $b = New-Object byte[] 65536; $rng.NextBytes($b); [IO.File]::WriteAllBytes($dh, $b)
  $dprof = Join-Path $tmp 'draft.yaml'
  [IO.File]::WriteAllText($dprof, ("# a test profile with a drafter of its own`nserver:`n  port: 18394`nmodels:`n  a:`n    model: C:/nowhere/m.rad`n" +
    "    draft-model: C:/nowhere/d.rad`n    # brilliance-fetch-draft: brl-test/draft main d.rad`n" +
    "    # brilliance-draft-note: about 26 tok/s with it, about 21 without (a test note)`n    num-speculative-tokens: 3`n"))
  $dstore = Join-Path $tmp 'draft store'
  $dgot = Join-Path $dstore 'brl-test\draft\d.rad'
  function RunAsked([string]$answer, [string[]]$a, [switch]$NoStart) {
    $keep = @{}
    foreach ($k in 'BRILLIANCE_SERVE_TEST_INTERACTIVE', 'BRILLIANCE_SERVE_TEST_NO_START') { $keep[$k] = [Environment]::GetEnvironmentVariable($k) }
    $env:BRILLIANCE_SERVE_TEST_INTERACTIVE = '1'
    $env:BRILLIANCE_SERVE_TEST_NO_START = $(if ($NoStart) { '1' } else { $null })
    try {
      $ErrorActionPreference = 'Continue'
      $o = $answer | & powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $serve @a 2>&1 | ForEach-Object { "$_" }
      $rc = $LASTEXITCODE
      $ErrorActionPreference = 'Stop'
    } finally { foreach ($k in $keep.Keys) { [Environment]::SetEnvironmentVariable($k, $keep[$k]) } }
    return [pscustomobject]@{ Out = ($o -join "`n"); Rc = $rc }
  }
  $env:BRILLIANCE_HF_CACHE = $dstore
  # no console (powershell -NonInteractive), -WhatIf: warned, the plan with its size, served without
  $before = Transfers 'd.rad'
  $r = Run $serve @($dprof, '-Bus', '3', '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "WARNING: the drafter of 'a' is missing: C:/nowhere/d.rad is not there") -and (Has $r.Out 'about 26 tok/s with it, about 21 without (a test note)') -and
         (Has $r.Out 'd.rad  65,536 bytes, to fetch')) "missing drafter, no console: the warning, the note and the download's size:`n$($r.Out)"
  Check ((Has $r.Out 'BRILLIANCE_MODEL_DRAFT=a=off') -and (Has $r.Out 'num-speculative-tokens 0 (environment (BRILLIANCE_MODEL_DRAFT))') -and -not (Has $r.Out 'draft-model C:/nowhere') -and
         -not (Has $r.Out '[Y/n]')) "missing drafter, no console: no question, served without speculation in radiance's own reading:`n$($r.Out)"
  Check ((Transfers 'd.rad') -eq $before -and -not (Test-Path -LiteralPath $dstore)) "missing drafter, no console: nothing transferred or created"
  # a console with -NoPrompt: the same, no question
  $r = RunAsked 'y' @($dprof, '-Bus', '3', '-NoPrompt', '-Exe', $Exe) -NoStart
  Check ($r.Rc -eq 0 -and -not (Has $r.Out '[Y/n]') -and (Has $r.Out "serving 'a' without speculation (-NoPrompt)") -and (Has $r.Out 'BRILLIANCE_MODEL_DRAFT=a=off') -and
         (Has $r.Out "-Fetch (it fetches the drafter with the model)") -and -not (Test-Path -LiteralPath $dgot)) "-NoPrompt: no question, served without it, how to fetch it later:`n$($r.Out)"
  # a console, answered no: served without speculation, nothing fetched
  $r = RunAsked 'n' @($dprof, '-Bus', '3', '-Exe', $Exe) -NoStart
  Check ($r.Rc -eq 0 -and (Has $r.Out "Download the drafter of 'a' (65,536 bytes, 0.00 GiB) now?") -and (Has $r.Out "serving 'a' without speculation (as answered)") -and
         (Has $r.Out 'num-speculative-tokens 0 (environment (BRILLIANCE_MODEL_DRAFT))') -and -not (Test-Path -LiteralPath $dgot)) "asked, no: served without it, nothing fetched:`n$($r.Out)"
  Check ((Transfers 'd.rad') -eq $before) "asked, no: nothing transferred"
  # a console, answered yes: fetched, checked, and served as the drafter
  $r = RunAsked 'y' @($dprof, '-Bus', '3', '-Exe', $Exe) -NoStart
  Check ($r.Rc -eq 0 -and (Test-Path -LiteralPath $dgot) -and (Sha $dgot) -eq (Sha $dh) -and (Has $r.Out "hfget: verified $dgot")) "asked, yes: the drafter is fetched and verified:`n$($r.Out)"
  Check ((Has $r.Out "BRILLIANCE_MODEL_DRAFT=a=$dgot") -and (Has $r.Out "draft-model $dgot (environment (BRILLIANCE_MODEL_DRAFT))") -and (Has $r.Out 'num-speculative-tokens 3 (models.a.num-speculative-tokens)')) "asked, yes: radiance reads the fetched drafter, speculation kept:`n$($r.Out)"
  Check (([IO.File]::ReadAllText($dprof)).Contains('draft-model: C:/nowhere/d.rad')) "the profile is not edited"
  # later starts: the copy that fetch left is served, nothing asked or transferred
  $before = Transfers 'd.rad'
  $r = RunAsked 'n' @($dprof, '-Bus', '3', '-Exe', $Exe) -NoStart
  Check ($r.Rc -eq 0 -and (Has $r.Out 'serving the copy a complete fetch left') -and -not (Has $r.Out '[Y/n]') -and -not (Has $r.Out 'WARNING') -and
         (Has $r.Out "draft-model $dgot (environment (BRILLIANCE_MODEL_DRAFT))") -and (Transfers 'd.rad') -eq $before) "a fetched drafter is served later, nothing asked or transferred:`n$($r.Out)"
  $r = Run $serve @($dprof, '-Check', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "draft-model $dgot (environment (BRILLIANCE_MODEL_DRAFT))")) "-Check reads the fetched drafter too:`n$($r.Out)"
  $env:BRILLIANCE_HF_CACHE = $null
  # -Check with the drafter missing: reported only (no question, no plan, no override)
  $r = RunAsked 'n' @($dprof, '-Check', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "WARNING: the drafter of 'a' is missing") -and (Has $r.Out 'a start asks whether to download it') -and -not (Has $r.Out '[Y/n]') -and
         -not (Has $r.Out 'to fetch') -and (Has $r.Out 'draft-model C:/nowhere/d.rad (models.a.draft-model)')) "-Check: reported, nothing asked or planned:`n$($r.Out)"
  # -Cpu serves no drafter: nothing to warn about, and radiance opens none
  $r = Run $serve @($dprof, '-Cpu', '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and -not (Has $r.Out 'WARNING') -and -not (Has $r.Out 'draft-model ') -and (Has $r.Out 'num-speculative-tokens 0 (environment (BRILLIANCE_MODEL_SPECULATION))')) "-Cpu: no drafter warning, no drafter opened:`n$($r.Out)"
  # -Fetch gets the model and the drafter, both verified, both served
  $both = Join-Path $tmp 'both.yaml'
  [IO.File]::WriteAllText($both, ("# brilliance-fetch: brl-test/one main m.rad`nserver:`n  port: 18395`nmodels:`n  a:`n    model: C:/nowhere/m.rad`n" +
    "    draft-model: C:/nowhere/d.rad`n    # brilliance-fetch-draft: brl-test/draft main d.rad`n    num-speculative-tokens: 3`n"))
  $fstore = Join-Path $tmp 'fetch both'
  $r = Run $serve @($both, '-Fetch', '-ModelDir', $fstore, '-Check', '-Exe', $Exe)
  $fm = Join-Path $fstore 'brl-test\one\m.rad'; $fd = Join-Path $fstore 'brl-test\draft\d.rad'
  Check ($r.Rc -eq 0 -and (Has $r.Out "model a = $fm, tp 1") -and (Has $r.Out "draft-model $fd (environment (BRILLIANCE_MODEL_DRAFT))") -and
         (Sha $fm) -eq (Sha $src) -and (Sha $fd) -eq (Sha $dh) -and -not (Has $r.Out 'WARNING')) "-Fetch: the model and its drafter, both verified and served:`n$($r.Out)"
  $r = Run $serve @($both, '-Fetch', '-ModelDir', (Join-Path $tmp 'fetch both plan'), '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "-Fetch: the drafter of 'a', brl-test/draft at main") -and (Has $r.Out 'd.rad  65,536 bytes, to fetch') -and
         -not (Test-Path -LiteralPath (Join-Path $tmp 'fetch both plan'))) "-Fetch -WhatIf: the drafter's plan too, nothing created:`n$($r.Out)"
  # -Fetch with -Model (the Desktop's download of a local model's missing files, plugload-2612): a drafter
  # already fetched is served from the store, not fetched again; a missing one is planned, and no model.
  $before = Transfers 'd.rad'
  $r = Run $serve @($both, '-Fetch', '-ModelDir', $fstore, '-Model', $fm, '-Check', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "draft-model $fd (environment (BRILLIANCE_MODEL_DRAFT))") -and -not (Has $r.Out "-Fetch: the drafter of 'a'") -and
         (Transfers 'd.rad') -eq $before) "-Fetch with -Model, the drafter here: used, nothing fetched:`n$($r.Out)"
  $r = Run $serve @($both, '-Fetch', '-ModelDir', (Join-Path $tmp 'fetch both plan'), '-Model', $fm, '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out 'd.rad  65,536 bytes, to fetch') -and -not (Has $r.Out 'm.rad  1,048,576 bytes, to fetch')) "-Fetch with -Model, the drafter missing: the drafter alone is planned:`n$($r.Out)"
  # -Fetch of a profile that declares only its drafter's source
  $r = Run $serve @($dprof, '-Fetch', '-ModelDir', (Join-Path $tmp 'fetch draft only'), '-Check', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out 'names no source for its model') -and (Has $r.Out "draft-model $(Join-Path $tmp 'fetch draft only\brl-test\draft\d.rad') (environment (BRILLIANCE_MODEL_DRAFT))")) "-Fetch, a drafter source only: the drafter is fetched:`n$($r.Out)"
  # radiance's reader: BRILLIANCE_MODEL_DRAFT by model name, and what it refuses
  $two = Join-Path $tmp 'two.yaml'
  [IO.File]::WriteAllText($two, "server:`n  port: 18396`nmodels:`n  a:`n    model: C:/nowhere/m.rad`n    draft-model: C:/nowhere/d.rad`n    num-speculative-tokens: 3`n  b:`n    model: C:/nowhere/n.rad`n    draft-model: C:/nowhere/e.rad`n    num-speculative-tokens: 3`n")
  function RadCheck([string]$cfg, [string]$draft) {
    $keep = $env:BRILLIANCE_MODEL_DRAFT; $env:BRILLIANCE_MODEL_DRAFT = $draft
    try { $ErrorActionPreference = 'Continue'; $o = & $Exe --config $cfg --check 2>&1 | ForEach-Object { "$_" }; $rc = $LASTEXITCODE; $ErrorActionPreference = 'Stop' }
    finally { $env:BRILLIANCE_MODEL_DRAFT = $keep }
    return [pscustomobject]@{ Out = ($o -join "`n"); Rc = $rc }
  }
  $r = RadCheck $two 'b=off|a=C:/else/d2.rad'
  Check ($r.Rc -eq 0 -and (Has $r.Out 'model a: model from models.a.model, num-speculative-tokens 3 (models.a.num-speculative-tokens), draft-model C:/else/d2.rad (environment (BRILLIANCE_MODEL_DRAFT))') -and
         (Has $r.Out 'model b: model from models.b.model, num-speculative-tokens 0 (environment (BRILLIANCE_MODEL_DRAFT))') -and -not (Has $r.Out 'e.rad')) "BRILLIANCE_MODEL_DRAFT, by name: one replaced, one off:`n$($r.Out)"
  $r = RadCheck $two 'off'
  Check ($r.Rc -ne 0 -and (Has $r.Out "BRILLIANCE_MODEL_DRAFT item 'off' names no model of a, b")) "BRILLIANCE_MODEL_DRAFT without a name beside two models is refused:`n$($r.Out)"
  $r = RadCheck $two 'a='
  Check ($r.Rc -ne 0 -and (Has $r.Out 'BRILLIANCE_MODEL_DRAFT gives a no value')) "BRILLIANCE_MODEL_DRAFT with an empty value is refused:`n$($r.Out)"
  $r = RadCheck $dprof 'off'
  Check ($r.Rc -eq 0 -and (Has $r.Out 'num-speculative-tokens 0 (environment (BRILLIANCE_MODEL_DRAFT))') -and -not (Has $r.Out 'draft-model ')) "BRILLIANCE_MODEL_DRAFT=off with one model: no drafter, no drafting:`n$($r.Out)"
  # -Draft: this start's drafter for one model (a file, or off), past the drafter check, the profile
  # unedited; -ModelName says which model of several, and needs no -Model then.
  $own = Join-Path $tmp 'own drafter.rad'
  [IO.File]::WriteAllBytes($own, [byte[]](1..64))
  $r = Run $serve @($dprof, '-Bus', '3', '-Draft', $own, '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "-Draft: 'a' drafts with $own") -and (Has $r.Out "draft-model $own (environment (BRILLIANCE_MODEL_DRAFT))") -and
         -not (Has $r.Out 'WARNING') -and (Has $r.Out 'num-speculative-tokens 3 (models.a.num-speculative-tokens)')) "-Draft FILE: served as the drafter, no warning:`n$($r.Out)"
  $r = Run $serve @($dprof, '-Bus', '3', '-Draft', 'off', '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "-Draft off: 'a' serves without its drafter") -and (Has $r.Out 'num-speculative-tokens 0 (environment (BRILLIANCE_MODEL_DRAFT))') -and
         -not (Has $r.Out 'WARNING') -and -not (Has $r.Out 'draft-model ')) "-Draft off: no drafter, no drafting, no warning:`n$($r.Out)"
  $r = Run $serve @($dprof, '-Bus', '3', '-Draft', (Join-Path $tmp 'no such drafter.rad'), '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out 'no such file')) "-Draft of a missing file is refused:`n$($r.Out)"
  $r = Run $serve @($dprof, '-Cpu', '-Draft', 'off', '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out '-Cpu serves no drafter')) "-Draft with -Cpu is refused:`n$($r.Out)"
  $r = Run $serve @($two, '-Bus', '3', '-Draft', 'off', '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out 'name the one with -ModelName')) "-Draft beside two models needs -ModelName:`n$($r.Out)"
  $r = Run $serve @($two, '-Bus', '3', '-Draft', $own, '-ModelName', 'b', '-NoPrompt', '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "draft-model $own (environment (BRILLIANCE_MODEL_DRAFT))") -and (Has $r.Out "BRILLIANCE_MODEL_DRAFT=b=$own|a=off") -and
         -not (Has $r.Out 'BRILLIANCE_MODEL_NAME')) "-Draft -ModelName b: b's drafter replaced, a's missing one handled, no model name without a path:`n$($r.Out)"

  # ======================================================================= the weight sidecar (THE SIDECAR)
  # A model's weight-sidecar: that is missing: warned about, offered in a console (yes fetches it), and
  # without a console the start stops naming the repository; -Fetch fetches it; -Sidecar FILE|off.
  $sh = Join-Path $tmp 'hub\brl-test\side\s.rad'
  [void][IO.Directory]::CreateDirectory((Split-Path -Parent $sh))
  $b = New-Object byte[] 32768; $rng.NextBytes($b); [IO.File]::WriteAllBytes($sh, $b)
  $sprof = Join-Path $tmp 'side.yaml'
  [IO.File]::WriteAllText($sprof, ("server:`n  port: 18397`nmodels:`n  a:`n    model: C:/nowhere/m.rad`n    weight-sidecar: C:/nowhere/s.rad`n" +
    "    # brilliance-fetch-sidecar: brl-test/side main s.rad`n"))
  $sstore = Join-Path $tmp 'side store'
  $sgot = Join-Path $sstore 'brl-test\side\s.rad'
  $env:BRILLIANCE_HF_CACHE = $sstore
  $r = Run $serve @($sprof, '-Bus', '3', '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "WARNING: the weight sidecar of 'a' is missing: C:/nowhere/s.rad") -and (Has $r.Out '-Fetch fetches it from brl-test/side at main') -and
         -not (Test-Path -LiteralPath $sstore)) "missing sidecar, -WhatIf: warned, the repository named, nothing fetched:`n$($r.Out)"
  $r = RunAsked '' @($sprof, '-Bus', '3', '-NoPrompt', '-Exe', $Exe) -NoStart
  Check ($r.Rc -ne 0 -and (Has $r.Out "stopped: the weight sidecar of 'a' is missing") -and (Has $r.Out 'brl-test/side')) "missing sidecar, no console: the start stops, naming the repository:`n$($r.Out)"
  $r = RunAsked 'n' @($sprof, '-Bus', '3', '-Exe', $Exe) -NoStart
  Check ($r.Rc -ne 0 -and (Has $r.Out 'Download the weight sidecar') -and (Has $r.Out 'stopped:') -and -not (Test-Path -LiteralPath $sgot)) "missing sidecar, asked, no: stops, nothing fetched:`n$($r.Out)"
  $r = RunAsked 'y' @($sprof, '-Bus', '3', '-Exe', $Exe) -NoStart
  Check ($r.Rc -eq 0 -and (Sha $sgot) -eq (Sha $sh) -and (Has $r.Out "weight-sidecar $sgot (environment (BRILLIANCE_MODEL_SIDECAR))")) "missing sidecar, asked, yes: fetched, verified and read by radiance:`n$($r.Out)"
  $r = Run $serve @($sprof, '-Check', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out 'serving the copy a complete fetch left') -and (Has $r.Out "weight-sidecar $sgot (environment (BRILLIANCE_MODEL_SIDECAR))")) "a fetched sidecar is served later without asking:`n$($r.Out)"
  $env:BRILLIANCE_HF_CACHE = $null
  $r = Run $serve @($sprof, '-Fetch', '-ModelDir', (Join-Path $tmp 'fetch side'), '-Check', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "weight-sidecar $(Join-Path $tmp 'fetch side\brl-test\side\s.rad') (environment (BRILLIANCE_MODEL_SIDECAR))")) "-Fetch fetches the declared sidecar:`n$($r.Out)"
  $r = Run $serve @($sprof, '-Bus', '3', '-Sidecar', 'off', '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "-Sidecar off: 'a' serves without its weight sidecar") -and -not (Has $r.Out 'weight-sidecar ') -and -not (Has $r.Out 'WARNING')) "-Sidecar off: no sidecar, no warning:`n$($r.Out)"
  $r = Run $serve @($sprof, '-Bus', '3', '-Sidecar', $own, '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "weight-sidecar $own (environment (BRILLIANCE_MODEL_SIDECAR))")) "-Sidecar FILE: served in place of the profile's:`n$($r.Out)"
  $r = Run $serve @($sprof, '-Bus', '3', '-Env', 'BRILLIANCE_MODEL_SIDECAR=x', '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out '-Sidecar and the sidecar check set it')) "-Env BRILLIANCE_MODEL_SIDECAR is refused:`n$($r.Out)"
  # A sidecar not at the profile's path but beside the model (a fetched repository's folder).
  $bdir = Join-Path $tmp 'beside dir'
  [void][IO.Directory]::CreateDirectory($bdir)
  [IO.File]::WriteAllBytes((Join-Path $bdir 'm.rad'), [byte[]](1, 2, 3))
  Copy-Item -LiteralPath $sh (Join-Path $bdir 's.rad')
  $r = Run $serve @($sprof, '-Model', (Join-Path $bdir 'm.rad'), '-Check', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "using $(Join-Path $bdir 's.rad'), beside the model") -and
         (Has $r.Out "weight-sidecar $(Join-Path $bdir 's.rad') (environment (BRILLIANCE_MODEL_SIDECAR))")) "a sidecar beside the model is used:`n$($r.Out)"

  # Desktop: A already has a complete draft, B has neither companion.
  $vision = Join-Path $tmp 'desktop-vision.yaml'
  [IO.File]::WriteAllText($vision, [IO.File]::ReadAllText($both) +
    "    weight-sidecar: C:/nowhere/s.rad`n    # brilliance-fetch-sidecar: brl-test/side main s.rad`n")
  function LocalFile([string]$path) {
    $file = Get-Item -LiteralPath $path
    return @{ path = $path; size = $file.Length; mtime = [string]$file.LastWriteTimeUtc.ToFileTimeUtc() }
  }
  $draftCall = @{ kind = 'draft'; repo = 'brl-test/draft'; revision = 'main'; file = 'd.rad' }
  $sideCall = @{ kind = 'sidecar'; repo = 'brl-test/side'; revision = 'main'; file = 's.rad' }
  $storeB = Join-Path $tmp 'desktop B'
  $uiArgs = @($vision, '-NoPrompt', '-Model', $fm, '-Check', '-Exe', $Exe)
  $plan = @{ destination = $storeB; local = @{ model = (LocalFile $fm) }; files = @($sideCall) }
  $env:BRILLIANCE_DESKTOP_FETCH_PLAN = ConvertTo-Json $plan -Depth 6 -Compress
  $prior = HubLog
  $r = Run $serve ($uiArgs + @('-Fetch', '-ModelDir', $storeB))
  Check ($r.Rc -ne 0 -and (Has $r.Out 'download details changed') -and (HubLog) -ceq $prior) "Desktop refuses an unreviewed draft before any Hub call: $($r.Out)"
  foreach ($dest in $fstore, $storeB) {
    $plan.destination = $dest
    if ($dest -eq $fstore) { $plan.local.draft = LocalFile $fd }
    else { $plan.local.Remove('draft'); $plan.files = @($draftCall, $sideCall) }
    $env:BRILLIANCE_DESKTOP_FETCH_PLAN = ConvertTo-Json $plan -Depth 6 -Compress
    $ds = Transfers 'd.rad'; $ss = Transfers 's.rad'; $ms = Transfers 'm.rad'
    $r = Run $serve ($uiArgs + @('-Fetch', '-ModelDir', $dest))
    Check ($r.Rc -eq 0 -and (Transfers 'd.rad') -eq ($ds + $plan.files.Count - 1) -and
           (Transfers 's.rad') -eq ($ss + 1) -and (Transfers 'm.rad') -eq $ms) "Desktop fetches exactly the reviewed companions in $dest : $($r.Out)"
    $env:BRILLIANCE_DESKTOP_FETCH_PLAN = 'offline'
    $env:BRILLIANCE_HF_CACHE = $dest
    $prior = HubLog
    $r = Run $serve $uiArgs
    Check ($r.Rc -eq 0 -and (HubLog) -ceq $prior -and (Has $r.Out (Join-Path $dest 'brl-test\draft\d.rad')) -and
           (Has $r.Out (Join-Path $dest 'brl-test\side\s.rad'))) "Desktop reuses both companions offline: $($r.Out)"
  }
  # A new primary in B can reuse the same two companions. A changed revision
  # must be refused even when the file name and the destination still match.
  $primary = @{kind = 'model'; repo = 'brl-test/one'; revision = 'other'; file = 'm.rad'}
  $full = @{ destination = $storeB; files = @($primary); local = @{
    draft = (LocalFile (Join-Path $storeB 'brl-test\draft\d.rad'))
    sidecar = (LocalFile (Join-Path $storeB 'brl-test\side\s.rad')) } }
  $fullArgs = @($vision, '-NoPrompt', '-Fetch', '-ModelDir', $storeB, '-Check', '-Exe', $Exe)
  $env:BRILLIANCE_DESKTOP_FETCH_PLAN = ConvertTo-Json $full -Depth 6 -Compress
  $r = Run $serve $fullArgs
  Check ($r.Rc -ne 0 -and (Has $r.Out 'download details changed') -and (HubLog) -ceq $prior) "Desktop refuses an altered revision: $($r.Out)"
  $primary.revision = 'main'
  $env:BRILLIANCE_DESKTOP_FETCH_PLAN = ConvertTo-Json $full -Depth 6 -Compress
  $r = Run $serve $fullArgs
  Check ($r.Rc -eq 0 -and (Transfers 'm.rad') -eq ($ms + 1) -and
         -not ((HubLog).Substring($prior.Length) -match 'brl-test/(draft|side)')) "Desktop fetches only the primary: $($r.Out)"
  $prior = HubLog
  $env:BRILLIANCE_DESKTOP_FETCH_PLAN = 'offline'
  $env:BRILLIANCE_HF_CACHE = Join-Path $tmp 'no drafter'
  $r = Run $serve @($dprof, '-NoPrompt', '-Bus', '3', '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (HubLog) -ceq $prior -and (Has $r.Out 'BRILLIANCE_MODEL_DRAFT=a=off')) "Desktop never requests a missing draft plan offline: $($r.Out)"
  $env:BRILLIANCE_DESKTOP_FETCH_PLAN = $null
  $env:BRILLIANCE_HF_CACHE = $null

  # ======================================================================= the chat template (THE CHAT TEMPLATE)
  # override-chat-template: at a path that is not there (a profile written for D:\models\hf on a machine
  # whose models are elsewhere): the copy beside the model, else -Fetch's from the line, else the store's;
  # missing, the start stops naming the line. The profile's own path wins when it is there.
  $th = Join-Path $tmp 'hub\brl-test\tmpl\t.jinja'
  [void][IO.Directory]::CreateDirectory((Split-Path -Parent $th))
  [IO.File]::WriteAllText($th, "{% for m in messages %}{{ m.content }}{% endfor %}")
  $tprof = Join-Path $tmp 'tmpl.yaml'
  [IO.File]::WriteAllText($tprof, ("server:`n  port: 18398`nmodels:`n  a:`n    model: C:/nowhere/m.rad`n    override-chat-template: C:/nowhere/t.jinja`n" +
    "    # brilliance-fetch-template: brl-test/tmpl main t.jinja`n"))
  $tstore = Join-Path $tmp 'tmpl store'
  $tgot = Join-Path $tstore 'brl-test\tmpl\t.jinja'
  $env:BRILLIANCE_HF_CACHE = $tstore
  $r = Run $serve @($tprof, '-Check', '-Exe', $Exe)
  Check ((Has $r.Out "WARNING: the chat template of 'a' is missing: C:/nowhere/t.jinja") -and (Has $r.Out '-Fetch fetches it from brl-test/tmpl at main, the file t.jinja (the profile''s brilliance-fetch-template line)') -and
         -not (Test-Path -LiteralPath $tstore)) "missing template, -Check: warned, the line named, nothing fetched:`n$($r.Out)"
  $r = RunAsked '' @($tprof, '-Bus', '3', '-NoPrompt', '-Exe', $Exe) -NoStart
  Check ($r.Rc -ne 0 -and (Has $r.Out "stopped: the chat template of 'a' is missing (C:/nowhere/t.jinja)") -and (Has $r.Out 'brilliance-fetch-template line')) "missing template, no console: the start stops, naming the line:`n$($r.Out)"
  $env:BRILLIANCE_HF_CACHE = $null
  $r = Run $serve @($tprof, '-Fetch', '-ModelDir', $tstore, '-Check', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Sha $tgot) -eq (Sha $th) -and (Has $r.Out "using $tgot (its brilliance-fetch-template line)") -and
         (Has $r.Out "override-chat-template $tgot (environment (BRILLIANCE_MODEL_TEMPLATE))")) "-Fetch fetches the template to another store, and radiance reads it:`n$($r.Out)"
  $env:BRILLIANCE_HF_CACHE = $tstore
  $r = Run $serve @($tprof, '-Check', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "using the copy a complete fetch left, $tgot")) "a fetched template is used later without -Fetch:`n$($r.Out)"
  $env:BRILLIANCE_HF_CACHE = $null
  # -Fetch with -Model (plugload-2612): a template a complete fetch left in the store is used, not fetched again.
  $before = Transfers 't.jinja'
  $r = Run $serve @($tprof, '-Fetch', '-ModelDir', $tstore, '-Model', (Join-Path $bdir 'm.rad'), '-Check', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "using the copy a complete fetch left, $tgot") -and -not (Has $r.Out "-Fetch: the chat template of 'a'") -and
         (Transfers 't.jinja') -eq $before) "-Fetch with -Model, the template in the store: used, nothing fetched:`n$($r.Out)"
  Copy-Item -LiteralPath $th (Join-Path $bdir 't.jinja')
  $r = Run $serve @($tprof, '-Model', (Join-Path $bdir 'm.rad'), '-Check', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "using $(Join-Path $bdir 't.jinja'), beside the model") -and
         (Has $r.Out "override-chat-template $(Join-Path $bdir 't.jinja') (environment (BRILLIANCE_MODEL_TEMPLATE))")) "a template beside the model is used:`n$($r.Out)"
  $lit = Join-Path $tmp 'literal.jinja'
  [IO.File]::WriteAllText($lit, '{{ messages }}')
  $lprof = Join-Path $tmp 'tmpl-literal.yaml'
  [IO.File]::WriteAllText($lprof, ("server:`n  port: 18398`nmodels:`n  a:`n    model: $($bdir.Replace('\', '/'))/m.rad`n    override-chat-template: $($lit.Replace('\', '/'))`n" +
    "    # brilliance-fetch-template: brl-test/tmpl main t.jinja`n"))
  $r = Run $serve @($lprof, '-Check', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and -not (Has $r.Out 'BRILLIANCE_MODEL_TEMPLATE') -and -not (Has $r.Out 'beside the model')) "the profile's own template wins when it is there:`n$($r.Out)"
  $r = Run $serve @($tprof, '-Bus', '3', '-Env', 'BRILLIANCE_MODEL_TEMPLATE=x', '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out 'the chat template check sets it')) "-Env BRILLIANCE_MODEL_TEMPLATE is refused:`n$($r.Out)"
  # ======================================================================= the Looper adapter (THE LOOPER ADAPTER)
  # plugin-options looper-adapter: at a path that is not there: a copy found by its repository in the model
  # folders, else -Fetch's from the brilliance-fetch-adapter line (the .safetensors and its .json); missing,
  # -Check warns and a start stops naming the line. The profile's own path wins when it is there. radiance
  # reads the substitute as BRILLIANCE_MODEL_ADAPTER. A build without the Looper's home skips these.
  $looperHome = @('..\radiance_home_looper', '..\share\radiance-looper') | ForEach-Object { Join-Path (Split-Path -Parent $Exe) $_ } |
    Where-Object { Test-Path -LiteralPath (Join-Path $_ 'architectures\qwen4exp_fp8.dll') } | Select-Object -First 1
  if (-not $looperHome) { Write-Host 'fetch_launch_test: no Looper plugin home beside radiance.exe; the adapter checks are skipped' }
  else {
    $ah = Join-Path $tmp 'hub\brl-test\adapt\a.safetensors'
    [void][IO.Directory]::CreateDirectory((Split-Path -Parent $ah))
    $b = New-Object byte[] 4096; $rng.NextBytes($b); [IO.File]::WriteAllBytes($ah, $b)
    [IO.File]::WriteAllText([IO.Path]::ChangeExtension($ah, '.json'), '{"passes": 2}')
    $aprofText = "server:`n  port: 18399`nmodels:`n  a:`n    model: C:/nowhere/m.rad`n    plugin-options:`n      qwen4exp_fp8:`n        looper-mode: hc-cascade`n" +
      "        looper-adapter: C:/brl-no-such-root/hf/brl-test/adapt/a.safetensors`n        # brilliance-fetch-adapter: brl-test/adapt main a.safetensors`n"
    $aprof = Join-Path $tmp 'adapter.yaml'
    [IO.File]::WriteAllText($aprof, $aprofText)
    $astore = Join-Path $tmp 'adapter store'
    $agot = Join-Path $astore 'brl-test\adapt\a.safetensors'
    $env:BRILLIANCE_HF_CACHE = $astore
    $r = Run $serve @($aprof, '-Check', '-Exe', $Exe)
    Check ((Has $r.Out "WARNING: the Looper adapter of 'a' is missing: C:/brl-no-such-root/hf/brl-test/adapt/a.safetensors is not there") -and
           (Has $r.Out '-Fetch fetches it from brl-test/adapt at main, the file a.safetensors and its .json') -and -not (Test-Path -LiteralPath $astore)) "missing adapter, -Check: warned, the line named, nothing fetched:`n$($r.Out)"
    $r = RunAsked '' @($aprof, '-Bus', '3', '-NoPrompt', '-Exe', $Exe) -NoStart
    Check ($r.Rc -ne 0 -and (Has $r.Out "stopped: the Looper adapter of 'a' is missing") -and (Has $r.Out 'brl-test/adapt') -and (Has $r.Out 'docs\LOOP.md')) "missing adapter, no console: the start stops, naming the repository:`n$($r.Out)"
    $r = Run $serve @($aprof, '-Bus', '3', '-Env', 'BRILLIANCE_MODEL_ADAPTER=x', '-WhatIf', '-Exe', $Exe)
    Check ($r.Rc -ne 0 -and (Has $r.Out 'the Looper adapter check sets it')) "-Env BRILLIANCE_MODEL_ADAPTER is refused:`n$($r.Out)"
    $env:BRILLIANCE_HF_CACHE = $null
    $r = Run $serve @($aprof, '-Fetch', '-ModelDir', $astore, '-Check', '-Exe', $Exe)
    Check ($r.Rc -eq 0 -and (Test-Path -LiteralPath $agot) -and (Sha $agot) -eq (Sha $ah) -and (Test-Path -LiteralPath ([IO.Path]::ChangeExtension($agot, '.json'))) -and
           (Has $r.Out "looper-adapter=$agot (model)")) "-Fetch fetches the adapter and its .json, and radiance reads it:`n$($r.Out)"
    # Already in the model folder (BRILLIANCE_HF_CACHE), by its repository: found without -Fetch, no transfer.
    $before = Transfers 'a.safetensors'
    $env:BRILLIANCE_HF_CACHE = $astore
    $r = Run $serve @($aprof, '-Check', '-Exe', $Exe)
    Check ($r.Rc -eq 0 -and (Has $r.Out "using $agot (found by its repository, brl-test/adapt, in the model folder)") -and (Has $r.Out "looper-adapter=$agot (model)") -and
           (Transfers 'a.safetensors') -eq $before) "an adapter in the model folder is found by its repository:`n$($r.Out)"
    $env:BRILLIANCE_HF_CACHE = $null
    # In the folder the model sits in (<folder>\<owner>\<repo>\m.rad), with -Model: found there.
    $mdir = Join-Path $astore 'brl-test\base'
    [void][IO.Directory]::CreateDirectory($mdir)
    [IO.File]::WriteAllBytes((Join-Path $mdir 'm.rad'), [byte[]](1, 2, 3))
    $r = Run $serve @($aprof, '-Model', (Join-Path $mdir 'm.rad'), '-Check', '-Exe', $Exe)
    Check ($r.Rc -eq 0 -and (Has $r.Out "looper-adapter=$agot (model)")) "an adapter beside the model's repository folder is found:`n$($r.Out)"
    # -Model with -Fetch: the model given (in a folder with no adapter), only the adapter fetched (the
    # Desktop's companion download for a model that is here).
    $ldir = Join-Path $tmp 'lone\brl-test\base'
    [void][IO.Directory]::CreateDirectory($ldir)
    $lm = Join-Path $ldir 'm.rad'
    [IO.File]::WriteAllBytes($lm, [byte[]](1, 2, 3))
    $astore2 = Join-Path $tmp 'adapter store 2'
    $agot2 = Join-Path $astore2 'brl-test\adapt\a.safetensors'
    $r = Run $serve @($aprof, '-Model', $lm, '-Fetch', '-ModelDir', $astore2, '-Check', '-Exe', $Exe)
    Check ($r.Rc -eq 0 -and (Has $r.Out "-Fetch with -Model: the model is $lm") -and (Test-Path -LiteralPath $agot2) -and
           -not (Test-Path -LiteralPath (Join-Path $astore2 'brl-test\base')) -and (Has $r.Out "looper-adapter=$agot2 (model)")) "-Model with -Fetch: the model given, the adapter fetched:`n$($r.Out)"
    # The profile's own path wins when it is there.
    $oprof = Join-Path $tmp 'adapter-own.yaml'
    [IO.File]::WriteAllText($oprof, $aprofText.Replace('C:/brl-no-such-root/hf/brl-test/adapt/a.safetensors', $agot.Replace('\', '/')))
    $r = Run $serve @($oprof, '-Check', '-Exe', $Exe)
    Check ($r.Rc -eq 0 -and -not (Has $r.Out 'BRILLIANCE_MODEL_ADAPTER') -and -not (Has $r.Out 'is not there')) "the profile's own adapter wins when it is there:`n$($r.Out)"
  }
  # Relic uses the published conversion, not the BF16 source checkpoint.
  Stop-Hub
  $relicRepo = 'dad-vibes\ChatY2K-IQ8R-V4-Radiance'
  $relicFile = 'relic-y2k-20b-chat-iq8r-v4.rad'
  $relicHub = Join-Path $tmp "hub\$relicRepo"
  [void][IO.Directory]::CreateDirectory($relicHub)
  Copy-Item -LiteralPath $src (Join-Path $relicHub $relicFile)
  Copy-Item -LiteralPath $src (Join-Path $relicHub 'other.rad')
  Start-Hub -commit 'bfd2e2d36329f412dee3700325c81f053902ef8d'
  $relicStore = Join-Path $tmp 'relic store'
  $relicModel = Join-Path $relicStore "$relicRepo\$relicFile"
  $relicProfile = Join-Path $tmp 'relic-y2k-20b-iq8r-v4-1card.yaml'
  [IO.File]::WriteAllText($relicProfile, [IO.File]::ReadAllText((Join-Path $win 'profiles\relic-y2k-20b-iq8r-v4-1card.yaml')).Replace('D:/models/hf/', 'C:/brl-no-such-root/hf/'))
  $r = Run $serve @($relicProfile, '-Fetch', '-ModelDir', $relicStore, '-Check', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "model relicy2k = $relicModel, tp 1") -and
         (Transfers $relicFile) -eq 1 -and (Transfers 'other.rad') -eq 0) "Relic fetch selects the pinned one-card conversion:`n$($r.Out)"

  # Check the shipped Nano profile against the stand-in Hub. Only the pinned .rad belongs in the store.
  Stop-Hub
  $nanoRepo = '1337Hero\nemochonk-nano-native-radiance'
  $nanoFile = 'nemochonk-nano-iq8r.rad'
  $nanoHub = Join-Path $tmp "hub\$nanoRepo"
  [void][IO.Directory]::CreateDirectory($nanoHub)
  Copy-Item -LiteralPath $src (Join-Path $nanoHub $nanoFile)
  Copy-Item -LiteralPath $src (Join-Path $nanoHub 'nemochonk-nano-native.rad')
  Start-Hub -commit 'a917529abc0e5ae385d600b3dcab8bd0980ad584'
  $nanoStore = Join-Path $tmp 'nano store'
  $nanoModel = Join-Path $nanoStore "$nanoRepo\$nanoFile"
  $nanoProfile = Join-Path $tmp 'nemochonk-nano-2card.yaml'
  [IO.File]::WriteAllText($nanoProfile, [IO.File]::ReadAllText((Join-Path $win 'profiles\nemochonk-nano-2card.yaml')).Replace('D:/models/hf/', 'C:/brl-no-such-root/hf/'))
  $r = Run $serve @($nanoProfile, '-Fetch', '-ModelDir', $nanoStore, '-Check', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "model nemochonk-nano = $nanoModel, tp 2") -and
         (Has $r.Out 'kernels nano_r4d,libr4d,libgeneric,libavx,libref (server.kernels)') -and
         (Transfers $nanoFile) -eq 1 -and (Transfers 'nemochonk-nano-native.rad') -eq 0) "Nano fetch selects the IQ8R TP2 file and kernel order:`n$($r.Out)"

  # Each profile in this group pins one text container. A neighbouring file
  # must not turn the launch into a repository-wide download.
  foreach ($nemo in @(
    @{ Route = 'nemochonk-nano-ktq'; Cards = 2; Repo = 'keptn\nemochonk-nano-95B-a7b-preview-ktq'
       Revision = '65e6540f35e0cd196385f21a917ae71ea6d92256'; File = 'nemochonk-nano-95b-a7b-preview-ktq-v1-h385-g128-mtp2b-s98k.rad'
       Kernels = 'libr4d_nemochonk,nano_r4d,ktqi,libr4d,libgeneric,libavx,libref' }
    @{ Route = 'nemochonk-flash'; Cards = 4; Repo = 'EuLocal-Ai\NemoChonk-Flash-422B-A24B-IQ8R-Radiance'
       Revision = '68675b76221ad90de109982d763fd0b489ea6e60'; File = 'nemochonk-flash-422b-a24b-preview-iq8r.rad'
       Kernels = 'nano_r4d,libr4d,libgeneric,libavx,libref' }
  )) {
    Stop-Hub
    $folder = Join-Path $tmp "hub\$($nemo.Repo)"
    [void][IO.Directory]::CreateDirectory($folder)
    Copy-Item -LiteralPath $src (Join-Path $folder $nemo.File)
    Copy-Item -LiteralPath $src (Join-Path $folder 'nemo-unselected.rad')
    Start-Hub -commit $nemo.Revision
    $leaf = "$($nemo.Route)-$($nemo.Cards)card.yaml"
    $profilePath = Join-Path $tmp $leaf
    $sourcePath = Join-Path $win "profiles\$leaf"
    [IO.File]::WriteAllText($profilePath, [IO.File]::ReadAllText($sourcePath).Replace('D:/models/hf/', 'C:/brl-no-such-root/hf/'))
    $expected = Join-Path $nanoStore "$($nemo.Repo)\$($nemo.File)"
    $r = Run $serve @($profilePath, '-Fetch', '-ModelDir', $nanoStore, '-Check', '-Exe', $Exe)
    Check ($r.Rc -eq 0 -and (Has $r.Out "model $($nemo.Route) = $expected, tp $($nemo.Cards)") -and
           (Has $r.Out "kernels $($nemo.Kernels) (server.kernels)") -and (Transfers $nemo.File) -eq 1 -and
           (Transfers 'nemo-unselected.rad') -eq 0) "$leaf fetch and kernel order:`n$($r.Out)"
  }

  # An ERNIE profile as shipped, its model fetched to a store that is not D:\models\hf: the template comes
  # with it (the 0.4.1 bug: only the .rad was fetched, and the server could not read the template).
  Stop-Hub
  $erev = 'c5ed006bd22b94e3162513807f0399b931117da0'
  $erepo = Join-Path $tmp 'hub\gostar77\ernie-5.5-flash-iq8r-dspark-radiance'
  [void][IO.Directory]::CreateDirectory($erepo)
  $b = New-Object byte[] 65536; $rng.NextBytes($b); [IO.File]::WriteAllBytes((Join-Path $erepo 'ernie55-iq3rs-iq8r-h8-dspark-experimental.rad'), $b)
  Copy-Item -LiteralPath $th (Join-Path $erepo 'ernie55-chat-template.jinja')
  Start-Hub -commit $erev
  $estore = Join-Path $tmp 'ernie store'
  # The shipped profile with its D:\models\hf paths moved to a root that is not there, as on a machine
  # without D:\models\hf (on the test machine the shipped path exists, and would rightly win).
  # This shipped profile needs its routing recording beside the copied YAML.
  Copy-Item -LiteralPath (Join-Path $win 'profiles\ernie55-expert-profile.json') -Destination $tmp
  $eprof = Join-Path $tmp 'ernie55-4card-iq3rs-ppc-dspark.yaml'
  [IO.File]::WriteAllText($eprof, [IO.File]::ReadAllText((Join-Path $win 'profiles\ernie55-4card-iq3rs-ppc-dspark.yaml')).Replace('D:/models/hf/', 'C:/brl-no-such-root/hf/'))
  $r = Run $serve @($eprof, '-Fetch', '-ModelDir', $estore, '-Check', '-Exe', $Exe)
  $ejinja = Join-Path $estore 'gostar77\ernie-5.5-flash-iq8r-dspark-radiance\ernie55-chat-template.jinja'
  Check ((Test-Path -LiteralPath $ejinja) -and (Has $r.Out "using $ejinja") -and (Has $r.Out "override-chat-template $ejinja (environment (BRILLIANCE_MODEL_TEMPLATE))")) "an ERNIE profile fetched to another store gets its template:`n$($r.Out)"
} finally {
  Stop-Hub
  foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
  Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
Write-Host "fetch_launch_test: $($script:checks - $script:failed) of $($script:checks) checks hold"
if ($script:failed) { exit 1 }
exit 0
