#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: the manager's card probe as a child process with a time limit. No card is used and
  the HIP runtime is never loaded.
.DESCRIPTION
  ctest runs it (win\tests\CMakeLists.txt):
    powershell -File win\tests\serve_hip_probe_test.ps1
  The manager asks the HIP runtime for each card's PCI bus through radiance --list-cards, a process of
  its own. Here BRILLIANCE_SERVE_TEST_HIP_PROBE puts a stand-in program (a .cmd taking the same
  arguments) in the probe's place, and a radiance.cmd stub
  in radiance's (it prints the mask it was given), so nothing here touches a card. Exit 0 when every
  check holds, 1 otherwise (each failure printed).

    an answer     a probe that answers at once: -Bus maps through its table, as with the real one
    a stall       a probe that never answers within BRILLIANCE_SERVE_HIP_TIMEOUT_S: the launch stops
                  in about that time, the error names the probe's process, and that process is
                  left running (it is never ended by force); with or without -Bus
    the setting   a limit that is not a whole number from 1 to 3600 is refused
#>
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'serve_fixture.ps1')
$python = Get-ServePython
$manager = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\engine\manage.py')).Path
$script:failed = 0
$script:checks = 0
function Check([bool]$ok, [string]$what) {
  $script:checks++
  if (-not $ok) { $script:failed++; Write-Host "  FAIL $what" }
}
# Run the isolated manager and capture its output (whitespace collapsed, so a wrapped error line
# reads as one) and exit code, and how long it took. The real probe is never reached: every call
# names a stand-in, and no device table (BRILLIANCE_SERVE_TEST_DEVICES) so the probe path runs.
# Its temp folder is the test's own, where the probe's files are looked for afterwards.
function Serve([string[]]$a, [hashtable]$envSet) {
  $all = @{ BRILLIANCE_SERVE_TEST_DEVICES = $null; HIP_VISIBLE_DEVICES = $null; BRILLIANCE_SERVE_HIP_TIMEOUT_S = $null
            BRILLIANCE_SERVER_HOST = $null; BRILLIANCE_SERVER_PORT = $null; BRILLIANCE_SERVER_API_KEY = $null
            BRILLIANCE_DEVICE = $null; BRILLIANCE_SERVER_KERNELS = $null; BRILLIANCE_MODEL_SPECULATION = $null
            BRILLIANCE_MODEL_PATH = $null; BRILLIANCE_MODEL_NAME = $null; TEMP = $probeTemp; TMP = $probeTemp }
  foreach ($k in $envSet.Keys) { $all[$k] = $envSet[$k] }
  if (-not $all['BRILLIANCE_SERVE_TEST_HIP_PROBE']) { throw 'test error: every call names a stand-in probe' }
  $saved = @{}
  foreach ($k in $all.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $all[$k]) }
  $sw = [Diagnostics.Stopwatch]::StartNew()
  try {
    $ErrorActionPreference = 'Continue'
    $o = & $python -I -B $manager serve @a 2>&1 | ForEach-Object { "$_" }
    return [pscustomobject]@{ Out = (($o -join ' ') -replace '\s+', ' '); Rc = $LASTEXITCODE; S = $sw.Elapsed.TotalSeconds }
  } finally {
    $ErrorActionPreference = 'Stop'
    foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
  }
}
function Has([string]$text, [string]$part) { return $text.Contains($part) }

$tmp = Join-Path ([IO.Path]::GetTempPath()) ("brl-serve-hip-probe-test-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory $tmp | Out-Null
$probeTemp = Join-Path $tmp 'temp'
New-Item -ItemType Directory $probeTemp | Out-Null
$left = @()
try {
  $yaml = Join-Path $tmp 'probe.yaml'
  [IO.File]::WriteAllText($yaml, "server:`n  host: 127.0.0.1`n  port: 18377`nmodels:`n  a:`n    model: C:/nonexistent/a.rad`n")
  $stub = Join-Path $tmp 'radiance.cmd'
  [IO.File]::WriteAllText($stub, "@echo mask=%HIP_VISIBLE_DEVICES%`r`n@exit /b 0`r`n")
  # The probe is radiance --list-cards --out FILE --for-pid PID (issue #7); the stand-ins take the
  # same arguments. What the real one writes: the count, then each device's PCI id and integrated
  # flag. Here the iGPU (bus 0x21) is device 0 and the card on bus 3 device 1. It answers only when
  # it is given radiance's arguments and sees no HIP_VISIBLE_DEVICES (the manager clears it for the
  # whole numbering -Bus needs), so the probe is shown to get both.
  $answers = Join-Path $tmp 'answers.cmd'
  [IO.File]::WriteAllText($answers, (@(
    '@echo off',
    'if not "%~1"=="--list-cards" exit /b 2',
    'if not "%~2"=="--out" exit /b 2',
    'if not "%~4"=="--for-pid" exit /b 2',
    'if defined HIP_VISIBLE_DEVICES (> "%~3" echo error the probe saw HIP_VISIBLE_DEVICES=%HIP_VISIBLE_DEVICES%& exit /b 0)',
    '> "%~3.part" echo count 2',
    '>> "%~3.part" echo device 0 0000:21:00.0 1',
    '>> "%~3.part" echo device 1 0000:03:00.0 0',
    'move /y "%~3.part" "%~3" >nul',
    'exit /b 0') -join "`r`n") + "`r`n")
  $stalls = Join-Path $tmp 'stalls.cmd'
  $stallSeconds = 25
  [IO.File]::WriteAllText($stalls, "@echo off`r`nping -n $($stallSeconds + 1) 127.0.0.1 >nul`r`nexit /b 0`r`n")

  # ======================================================================= an answer
  $r = Serve @($yaml, '-Exe', $stub, '-Bus', '3') @{ BRILLIANCE_SERVE_TEST_HIP_PROBE = $answers }
  Check ($r.Rc -eq 0 -and (Has $r.Out 'mask=1')) "-Bus 3 maps through the probe's answer to HIP index 1:`n$($r.Out)"
  Check ($r.Out -match 'selected PCI bus 3 \(0x03\), HIP ordinal 1') "the selection names the card by bus:`n$($r.Out)"
  # no -Bus: every discrete card, the iGPU hidden, as before
  $r = Serve @($yaml, '-Exe', $stub) @{ BRILLIANCE_SERVE_TEST_HIP_PROBE = $answers }
  Check ($r.Rc -eq 0 -and (Has $r.Out 'mask=1') -and (Has $r.Out 'hidden from HIP: PCI bus 33 (0x21), integrated')) "no -Bus: the iGPU hidden:`n$($r.Out)"
  # a caller's HIP_VISIBLE_DEVICES: -Bus needs HIP's whole numbering, so the probe runs without it
  $r = Serve @($yaml, '-Exe', $stub, '-Bus', '3') @{ BRILLIANCE_SERVE_TEST_HIP_PROBE = $answers; HIP_VISIBLE_DEVICES = '0' }
  Check ($r.Rc -eq 0 -and (Has $r.Out 'mask=1') -and -not (Has $r.Out 'the probe saw')) "-Bus 3 under a caller's mask: the probe sees none:`n$($r.Out)"
  # a short limit that the answer is well within
  $r = Serve @($yaml, '-Exe', $stub, '-Bus', '3') @{ BRILLIANCE_SERVE_TEST_HIP_PROBE = $answers; BRILLIANCE_SERVE_HIP_TIMEOUT_S = '20' }
  Check ($r.Rc -eq 0 -and (Has $r.Out 'mask=1')) "an answer within the limit:`n$($r.Out)"

  # ======================================================================= a stall
  $limit = 3
  foreach ($c in @(@('-Bus', '3'), @())) {
    $what = if ($c.Count) { '-Bus 3' } else { 'no -Bus' }
    $r = Serve (@($yaml, '-Exe', $stub) + $c) @{ BRILLIANCE_SERVE_TEST_HIP_PROBE = $stalls; BRILLIANCE_SERVE_HIP_TIMEOUT_S = "$limit" }
    $o = $r.Out
    Write-Host "  ${what}: manage.py serve returned after $([math]::Round($r.S, 1)) s (limit $limit s), exit $($r.Rc)"
    Check ($r.Rc -ne 0 -and -not (Has $o 'mask=')) "${what}: a stalled probe stops the launch before radiance:`n$o"
    Check ($r.S -lt $limit + 12) "${what}: the launch returns soon after the limit ($([math]::Round($r.S, 1)) s, limit $limit s)"
    Check ((Has $o "the HIP runtime did not answer within $limit s while listing the cards") -and
           (Has $o 'The graphics driver may be busy: another program (a game, another GPU app) may be holding a card.') -and
           (Has $o 'Close it or restart Windows, then try again.')) "${what}: the error says what happened and what to do:`n$o"
    if ($o -match 'helper pid (\d+), left running') {
      $hp = [int]$Matches[1]
      $proc = Get-Process -Id $hp -ErrorAction SilentlyContinue
      Check ($null -ne $proc -and $proc.ProcessName -eq 'cmd') "${what}: the probe (pid $hp) is left running, not ended"
      if ($proc) { $left += $proc }
    } else {
      Check $false "${what}: the error names the probe's process id:`n$o"
    }
  }

  # Each probe left running ends by itself (a sleep here; a driver that answers, for real) and then
  # clears its own files. Every other probe's files went when the manager read them.
  foreach ($p in $left) { Check ($p.WaitForExit(($stallSeconds + 15) * 1000)) "the probe (pid $($p.Id)) ends by itself" }
  Start-Sleep -Milliseconds 500
  $files = @(Get-ChildItem -LiteralPath $probeTemp -Filter 'brilliance-hip-probe-*' -ErrorAction SilentlyContinue | ForEach-Object { $_.Name })
  Check ($files.Count -eq 0) "no probe files are left in the temp folder: $($files -join ', ')"

  # ======================================================================= the setting
  foreach ($v in @('soon', '0', '3601')) {
    $r = Serve @($yaml, '-Exe', $stub) @{ BRILLIANCE_SERVE_TEST_HIP_PROBE = $answers; BRILLIANCE_SERVE_HIP_TIMEOUT_S = $v }
    Check ($r.Rc -ne 0 -and -not (Has $r.Out 'mask=') -and (Has $r.Out "BRILLIANCE_SERVE_HIP_TIMEOUT_S='$v'") -and
           (Has $r.Out 'a whole number from 1 to 3600')) "BRILLIANCE_SERVE_HIP_TIMEOUT_S=$v is refused:`n$($r.Out)"
  }
} finally {
  # The stand-in stalls end by themselves (a sleep, no GPU); wait for them so the folder can go.
  foreach ($p in $left) { $p.WaitForExit(($stallSeconds + 10) * 1000) | Out-Null }
  Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
Write-Host "serve_hip_probe_test: $($script:checks - $script:failed) of $($script:checks) checks hold"
if ($script:failed) { exit 1 }
exit 0
