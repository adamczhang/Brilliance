#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance (BRT W1): the Python launcher, -Setup and the card list take the
  private runtime selector BRL_BRT_PRIVATE_IMPL (win\brt\brt.h) as radiance does, before they start any
  radiance process. No radiance, no HIP runtime, no card, no server, no network.
.DESCRIPTION
  ctest runs it (win\tests\CMakeLists.txt):
    powershell -File win\tests\serve_selector_test.ps1
  The package is a fixture: the checkout's manager, an isolated Python runtime, a profile and a
  radiance.cmd stub as radiance (-Exe) and as the card probe (BRILLIANCE_SERVE_TEST_HIP_PROBE). The stub
  writes one line per start to a log, naming its first argument and the selector it was handed, and
  answers --list-cards with a table (the iGPU on bus 0x21, a card on bus 3). Update checks are disabled.
  Each invocation gets a new Python process with the selector set in its
  environment alone. Exit 0 when every check holds, 1 otherwise (each failure printed).

    handed on     unset: every start as before, the same output, and every radiance
                  process (the probe, --check, the server) is handed the value unchanged
    refused       candidate, a wrong case, a space, any other value, a lower-case variable name: every
                  command that starts radiance (a start, -Bus, -WhatIf, -Check, -Cpu, -Background, -Advise,
                  -Install, -Setup, the Desktop's estimate) stops first, with radiance's reason and
                  what to do, the value never printed, and nothing started: no probe, no --check
    not refused   -Uninstall and -Setup -Show start no radiance and work as before
    not carried   a profile line or -Env naming it is refused; a settings.json key is not handed on
    late          a value changed in the launcher's process after its first reading stops the next
                  start (the card list), in either direction; an unchanged one does not
    refused probe a probe radiance refused (exit 2, nothing written) stops the launch, with or without
                  -Bus, and -Setup, before --check or a server
    order         the selector comes before the probe (one that would stall is never started) and
                  before the probe's time-limit setting; unset leaves that setting's refusal and the
                  no-card refusal as they were
#>
$ErrorActionPreference = 'Stop'
$win = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$script:failed = 0
$script:checks = 0
function Check([bool]$ok, [string]$what) {
  $script:checks++
  if (-not $ok) { $script:failed++; Write-Host "  FAIL $what" }
}
# A thrown message is wrapped at the console's width: compare without any white space.
function Flat([string]$t) { return ($t -replace '\s', '') }
function Has([string]$text, [string]$part) { return (Flat $text).Contains((Flat $part)) }
$utf8 = New-Object Text.UTF8Encoding($false)
function WriteText([string]$p, [string]$t) { [void][IO.Directory]::CreateDirectory((Split-Path -Parent $p)); [IO.File]::WriteAllText($p, $t, $utf8) }

$sel = 'BRL_BRT_PRIVATE_IMPL'
$base = $env:RAD_TEST_TMPDIR
if (-not $base) { $base = Join-Path (Split-Path -Parent $win) 'artifacts' }
$tmp = Join-Path $base ("brl-serve-selector-test-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory $tmp | Out-Null
# This process's own selector is put aside: each case sets the one its process gets.
$ambient = [Environment]::GetEnvironmentVariable($sel)
[Environment]::SetEnvironmentVariable($sel, $null)

# ---- the fixture
$P = Join-Path $tmp 'pkg here'
WriteText "$P\profiles\alpha.yaml" "server:`n  host: 127.0.0.1`n  port: 18379`nmodels:`n  alpha:`n    model: C:/nonexistent/alpha.rad`n"
WriteText "$P\profiles\carries.yaml" "# brilliance-env: $sel=reference`nserver:`n  host: 127.0.0.1`n  port: 18379`nmodels:`n  alpha:`n    model: C:/nonexistent/alpha.rad`n"
WriteText "$P\share\radiance\kernels\k.txt" 'k'
. (Join-Path $PSScriptRoot 'serve_fixture.ps1')
Install-ServeFixture $P
$python = "$P\runtime\python\python.exe"
$manager = "$P\engine\manage.py"
$sf = "$P\user\settings.json"
$log = Join-Path $tmp 'starts.log'
# The stub: one line per start (its first argument and the selector as it was handed), then radiance's
# answers. STUB_REFUSE=1 makes it refuse as radiance does for a selector (exit 2, a line on stderr,
# nothing written). It never loads anything.
$stub = "$P\bin\radiance.cmd"
WriteText $stub ((@(
  '@echo off',
  'if defined BRL_BRT_PRIVATE_IMPL (set "brlsel=[%BRL_BRT_PRIVATE_IMPL%]") else (set "brlsel=unset")',
  '>> "%SELECTOR_TEST_LOG%" echo %~1 sel=%brlsel%',
  'if "%STUB_REFUSE%"=="1" goto refuse',
  'if "%~1"=="--list-cards" goto cards',
  'if "%~1"=="--estimate-gpu-memory" goto estimate',
  'if not defined BRILLIANCE_SERVER_HOST set "BRILLIANCE_SERVER_HOST=127.0.0.1"',
  'if not defined BRILLIANCE_SERVER_PORT set "BRILLIANCE_SERVER_PORT=18379"',
  'if not defined BRILLIANCE_SERVER_API_KEY set "BRILLIANCE_SERVER_API_KEY=none"',
  'echo I radiance: server host %BRILLIANCE_SERVER_HOST% (stub), port %BRILLIANCE_SERVER_PORT% (stub), api key %BRILLIANCE_SERVER_API_KEY%',
  'exit /b 0',
  ':estimate',
  'echo estimate stub %STUB_ESTIMATE_EXIT% 1>&2',
  'exit /b %STUB_ESTIMATE_EXIT%',
  ':refuse',
  'echo radiance: refused by the stub 1>&2',
  'exit /b 2',
  ':cards',
  '> "%~3.part" echo count 2',
  '>> "%~3.part" echo device 0 0000:21:00.0 1',
  '>> "%~3.part" echo device 1 0000:03:00.0 0',
  'move /y "%~3.part" "%~3" >nul',
  'exit /b 0') -join "`r`n") + "`r`n")
# A probe that would stall: it marks that it ran, then waits. The selector cases must never start it.
$stallMark = Join-Path $tmp 'stall-ran.txt'
$stalls = "$P\bin\stalls.cmd"
WriteText $stalls "@echo off`r`n> `"$stallMark`" echo ran`r`nping -n 21 127.0.0.1 >nul`r`nexit /b 0`r`n"
# Change the selector between validation and the real card-list code, in the same process.
$driver = Join-Path $tmp 'late.py'
WriteText $driver @'
import os
from pathlib import Path
import sys

root, exe, first, then = sys.argv[1:]
sys.path.insert(0, root)
from engine import cards, settings


def select(value):
    if value == "unset":
        os.environ.pop("BRL_BRT_PRIVATE_IMPL", None)
    else:
        os.environ["BRL_BRT_PRIVATE_IMPL"] = value


select(first)
settings.assert_selector()
print("RESULT first ok")
select(then)
try:
    devices = cards.probe(Path(exe), setup=True)
except ValueError as exc:
    print("RESULT refused", exc)
else:
    print("RESULT cards", len(devices))

plain = settings.selector_refusal("zz-not-a-value")
if not plain or settings.selector_refusal("ref\xaderence") != plain:
    raise AssertionError("selector comparison must be ordinal")
for value in ("", "reference", "candidate", "Reference", "REFERENCE", " reference",
              "reference ", "Candidate", "candidate ", "ref", "reference,candidate"):
    why = settings.selector_refusal(value)
    result = "ok" if not why else "other" if why == plain else "shown"
    print(f"RESULT rule [{value}] {result}")
'@

# Guards: no radiance and no HIP runtime anywhere in the fixture, so nothing here can reach a card.
$real = @(Get-ChildItem -LiteralPath $tmp -Recurse -File | Where-Object { $_.Name -in 'radiance.exe', 'amdhip64_7.dll' })
if ($real.Count) { throw "test error: the fixture holds $($real.Name -join ', ')" }

# One Python process, its environment set for it alone and put back after; its output (white space kept)
# and exit code. Every serve command names the stub as radiance (-Exe) and as the probe, except -Uninstall
# and -Show, which start no radiance.
$controlled = @($sel, 'BRILLIANCE_SERVE_TEST_DEVICES', 'HIP_VISIBLE_DEVICES', 'BRILLIANCE_SERVE_HIP_TIMEOUT_S',
  'BRILLIANCE_SERVE_TEST_HIP_PROBE', 'BRILLIANCE_SERVE_TEST_NO_START', 'BRILLIANCE_SERVE_TEST_INTERACTIVE',
  'BRILLIANCE_SERVER_HOST', 'BRILLIANCE_SERVER_PORT', 'BRILLIANCE_SERVER_API_KEY', 'BRILLIANCE_DEVICE',
  'BRILLIANCE_SERVER_KERNELS', 'BRILLIANCE_MODEL_SPECULATION', 'BRILLIANCE_MODEL_PATH', 'BRILLIANCE_MODEL_NAME',
  'BRILLIANCE_HF_CACHE', 'BRILLIANCE_NO_UPDATE_CHECK', 'BRILLIANCE_FETCH_GATE', 'BRILLIANCE_FIRST_START_STATE',
  'RADIANCE_HOME', 'LOCALAPPDATA', 'TEMP', 'TMP', 'SELECTOR_TEST_LOG', 'STUB_REFUSE', 'STUB_ESTIMATE_EXIT')
$probeTemp = Join-Path $tmp 'temp'
New-Item -ItemType Directory $probeTemp | Out-Null
function Invoke-ManagerFixture([string]$file, [string[]]$a, [hashtable]$envSet) {
  $defaults = @{ BRILLIANCE_SERVE_TEST_HIP_PROBE = $stub; BRILLIANCE_NO_UPDATE_CHECK = '1'; LOCALAPPDATA = (Join-Path $tmp 'localappdata')
                 TEMP = $probeTemp; TMP = $probeTemp; SELECTOR_TEST_LOG = $log }
  # Each name as the case spells it (a lower-case selector name stays lower case in the child's block).
  $set = New-Object System.Collections.Generic.List[object]
  foreach ($k in $controlled) { if (-not $envSet.ContainsKey($k)) { $set.Add(@($k, $defaults[$k])) } }
  foreach ($k in $envSet.Keys) { $set.Add(@($k, $envSet[$k])) }
  $probe = $(if ($envSet.ContainsKey('BRILLIANCE_SERVE_TEST_HIP_PROBE')) { $envSet['BRILLIANCE_SERVE_TEST_HIP_PROBE'] } else { $stub })
  if ($probe -notin @($stub, $stalls)) { throw 'test error: the probe is always a stand-in' }
  Remove-Item -LiteralPath $log, $stallMark -Force -ErrorAction SilentlyContinue
  $saved = New-Object System.Collections.Generic.List[object]
  foreach ($kv in $set) { $saved.Add(@($kv[0], [Environment]::GetEnvironmentVariable($kv[0]))); [Environment]::SetEnvironmentVariable($kv[0], $kv[1]) }
  try {
    $ErrorActionPreference = 'Continue'
    if ($file -eq "$P\serve.ps1") {
      $o = & powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $file @a 2>&1 | ForEach-Object { "$_" }
    } else {
      $o = & $python -I -B $file @a 2>&1 | ForEach-Object { "$_" }
    }
    $rc = $LASTEXITCODE
  } finally {
    $ErrorActionPreference = 'Stop'
    for ($i = $saved.Count - 1; $i -ge 0; $i--) { [Environment]::SetEnvironmentVariable($saved[$i][0], $saved[$i][1]) }
  }
  $starts = @(if (Test-Path -LiteralPath $log) { [IO.File]::ReadAllLines($log) | Where-Object { $_ } })
  return [pscustomobject]@{ Out = ($o -join "`n"); Rc = $rc; Starts = $starts; Stalled = (Test-Path -LiteralPath $stallMark) }
}
function Serve([string[]]$a, [hashtable]$envSet = @{}) {
  $free = ($a -contains '-Uninstall') -or ($a -contains '-Show')
  $i = [Array]::IndexOf($a, '-Exe')
  if (-not $free -and ($i -lt 0 -or $a[$i + 1] -ne $stub)) { throw "test error: every serve command that may start radiance names the stub (-Exe): $($a -join ' ')" }
  return Invoke-ManagerFixture $manager (@('serve') + $a) $envSet
}
function Show($r) { return "exit $($r.Rc); starts: $($r.Starts -join ' | ')`n$($r.Out)" }

$svcName = 'Brilliance-selector-test-' + [Guid]::NewGuid().ToString('N').Substring(0, 8)
$noStart = @{ BRILLIANCE_SERVE_TEST_NO_START = '1' }
$whyCandidate = "$sel is retired. Unset it and restart. This build runs only Brilliance Runtime. Nothing was started"
$whyOther = $whyCandidate
$model = Join-Path $tmp 'alpha.rad'
WriteText $model 'not a model'
try {
  # ======================================================================= handed on
  $same = @{}
  foreach ($v in @($null)) {
    $shown = $(if ($null -eq $v) { 'unset' } else { "[$v]" })
    $what = "selector $shown"
    $e = @{ $sel = $v }
    # a start (decided in full, then shown as -WhatIf shows it), by bus: probe, then --check
    $r = Serve @('alpha', '-Exe', $stub, '-Bus', '3') ($noStart + $e)
    Check ($r.Rc -eq 0 -and (Has $r.Out 'HIP_VISIBLE_DEVICES=1') -and (Has $r.Out 'selected PCI bus 3 (0x03), HIP ordinal 1')) "${what}: a start by -Bus goes on as before:`n$(Show $r)"
    Check ($r.Starts.Count -ge 2 -and $r.Starts[0] -eq "--list-cards sel=$shown" -and
           @($r.Starts | Where-Object { $_ -ne "--list-cards sel=$shown" -and $_ -ne "--config sel=$shown" }).Count -eq 0) "${what}: the probe and --check are handed the value unchanged:`n$(Show $r)"
    Check (-not (Has $r.Out $sel)) "${what}: nothing printed about it:`n$(Show $r)"
    $same["bus$v"] = $r.Out
    # -WhatIf with no -Bus: every discrete card, the iGPU hidden, as before
    $r = Serve @('alpha', '-Exe', $stub, '-WhatIf') $e
    Check ($r.Rc -eq 0 -and (Has $r.Out 'hidden from HIP: PCI bus 33 (0x21), integrated') -and $r.Starts[0] -eq "--list-cards sel=$shown") "${what}: -WhatIf as before:`n$(Show $r)"
    $same["whatif$v"] = $r.Out
    # the server's own start (the stub answers at once): the value reaches it unchanged
    $r = Serve @('alpha', '-Exe', $stub, '-Bus', '3') $e
    Check ($r.Rc -eq 0 -and @($r.Starts | Where-Object { $_ -eq "--config sel=$shown" }).Count -eq 1 -and $r.Starts[-1] -eq "--config sel=$shown") "${what}: the server is started, handed the value unchanged:`n$(Show $r)"
    # -Check: --check and the machine report, no card
    $r = Serve @('alpha', '-Exe', $stub, '-Check') $e
    Check ($r.Rc -eq 0 -and $r.Starts.Count -eq 2 -and $r.Starts[0] -eq "--config sel=$shown" -and $r.Starts[1] -eq "--machine-report sel=$shown") "${what}: -Check as before:`n$(Show $r)"
    # -Install -WhatIf: the same steps, and nothing about the selector in the service's environment
    $r = Serve @('alpha', '-Exe', $stub, '-Bus', '3', '-Install', '-WhatIf', '-Name', $svcName) $e
    Check ($r.Rc -eq 0 -and (Has $r.Out "HIP_VISIBLE_DEVICES=1") -and -not (Has $r.Out $sel)) "${what}: -Install -WhatIf as before, the selector not in the service:`n$(Show $r)"
    $same["install$v"] = $r.Out
    # -Setup -NoPrompt: the cards from the probe, then the file
    Remove-Item -LiteralPath $sf -Force -ErrorAction SilentlyContinue
    $r = Serve @('-Setup', '-NoPrompt', '-Exe', $stub, '-Bus', '3') $e
    Check ($r.Rc -eq 0 -and (Test-Path -LiteralPath $sf) -and $r.Starts.Count -eq 1 -and $r.Starts[0] -eq "--list-cards sel=$shown") "${what}: -Setup lists the cards and writes the file:`n$(Show $r)"
    Remove-Item -LiteralPath $sf -Force -ErrorAction SilentlyContinue
  }
  # ======================================================================= refused
  $estimate = Join-Path $tmp 'estimate'
  New-Item -ItemType Directory $estimate | Out-Null
  # Desktop needs the actual exit to distinguish an admitted plan from a refusal with facts.
  # Exercise the real hidden, redirected estimate path, including a code other than 0 or 1.
  foreach ($want in 0, 1, 7) {
    $r = Serve @('alpha', '-Exe', $stub, '-EstimateDir', $estimate, '-Model', $model, '-Bus', '3') @{ STUB_ESTIMATE_EXIT = "$want" }
    $stderr = Join-Path $estimate 'plan.stderr.log'
    Check (@($r.Starts | Where-Object { $_ -like '--estimate-gpu-memory *' }).Count -eq 1 -and
           (Test-Path -LiteralPath $stderr) -and ([IO.File]::ReadAllText($stderr).Trim() -eq "estimate stub $want")) "estimate $want ran once and drained stderr:`n$(Show $r)"
    Check ($r.Rc -eq $want) "estimate exit $want reached Desktop:`n$(Show $r)"
  }
  $modes = [ordered]@{
    'a start by -Bus'  = @{ A = @('alpha', '-Exe', $stub, '-Bus', '3'); E = $noStart }
    'a start'          = @{ A = @('alpha', '-Exe', $stub); E = $noStart }
    'a server start'   = @{ A = @('alpha', '-Exe', $stub, '-Bus', '3'); E = @{} }
    '-WhatIf'          = @{ A = @('alpha', '-Exe', $stub, '-WhatIf'); E = @{} }
    '-Check -Bus'      = @{ A = @('alpha', '-Exe', $stub, '-Check', '-Bus', '3'); E = @{} }
    '-Cpu -WhatIf'     = @{ A = @('alpha', '-Exe', $stub, '-Cpu', '-WhatIf'); E = @{} }
    '-Background'      = @{ A = @('alpha', '-Exe', $stub, '-Background', '-Log', (Join-Path $tmp 'bg.log')); E = @{} }
    '-Advise'          = @{ A = @('alpha', '-Exe', $stub, '-Advise', '-AdviseDir', (Join-Path $tmp 'advise')); E = @{} }
    '-Install -WhatIf' = @{ A = @('alpha', '-Exe', $stub, '-Install', '-WhatIf', '-Name', $svcName); E = @{} }
    '-Setup'           = @{ A = @('-Setup', '-NoPrompt', '-Exe', $stub, '-Bus', '3'); E = @{} }
    'the estimate'     = @{ A = @('alpha', '-Exe', $stub, '-EstimateDir', $estimate, '-Model', $model, '-Bus', '3'); E = @{} }
  }
  $cases = @(
    @{ Name = $sel; V = 'reference'; Why = $whyOther; All = $true },
    @{ Name = $sel; V = 'candidate'; Why = $whyCandidate; All = $true },
    @{ Name = $sel; V = 'bogus-7f3a9c'; Why = $whyOther; All = $true },
    @{ Name = $sel; V = 'Reference'; Why = $whyOther; All = $false },
    @{ Name = $sel; V = 'reference '; Why = $whyOther; All = $false },
    @{ Name = $sel; V = ' candidate'; Why = $whyOther; All = $false },
    @{ Name = $sel.ToLowerInvariant(); V = 'candidate'; Why = $whyCandidate; All = $false })
  foreach ($c in $cases) {
    foreach ($m in $modes.Keys) {
      if (-not $c.All -and $m -ne 'a start by -Bus') { continue }
      $what = "$($c.Name)='$($c.V)', $m"
      $e = @{} + $modes[$m].E
      $e[$c.Name] = $c.V
      $r = Serve $modes[$m].A $e
      Check ($r.Rc -ne 0 -and (Has $r.Out $c.Why)) "${what}: refused with the reason and what to do:`n$(Show $r)"
      Check ($r.Starts.Count -eq 0) "${what}: no radiance process was started:`n$(Show $r)"
      if ($c.V -like 'bogus-*') { Check (-not (Has $r.Out $c.V)) "${what}: the value is not printed:`n$(Show $r)" }
      if ($m -eq '-Setup') { Check (-not (Test-Path -LiteralPath $sf)) "${what}: -Setup wrote nothing" }
    }
  }

  # ======================================================================= not refused
  foreach ($v in @($null, 'candidate')) {
    $r = Serve @('alpha', '-Uninstall', '-WhatIf', '-Name', $svcName) @{ $sel = $v }
    Check ($r.Rc -eq 0 -and (Has $r.Out "there is no service $svcName; -Uninstall would do nothing") -and $r.Starts.Count -eq 0) "-Uninstall with selector '$v' as before:`n$(Show $r)"
    $same["uninstall$v"] = $r.Out
    $r = Serve @('-Setup', '-Show') @{ $sel = $v }
    Check ($r.Rc -eq 0 -and (Has $r.Out 'not written yet') -and $r.Starts.Count -eq 0) "-Setup -Show with selector '$v' as before:`n$(Show $r)"
    $same["show$v"] = $r.Out
  }
  Check ($same['uninstall'] -ceq $same['uninstallcandidate'] -and $same['show'] -ceq $same['showcandidate']) "-Uninstall and -Show print the same with the selector set"
  # The packaged compatibility shim must give the same answer, including its exit status.
  $r = Invoke-ManagerFixture "$P\serve.ps1" @('-Setup', '-Show') @{ $sel = 'candidate' }
  Check ($r.Rc -eq 0 -and $r.Out -ceq $same['show'] -and $r.Starts.Count -eq 0) "packaged shim forwards -Show unchanged: $(Show $r)"
  $r = Invoke-ManagerFixture "$P\serve.ps1" @('alpha', '-Exe', $stub, '-Check') @{ $sel = 'candidate' }
  Check ($r.Rc -ne 0 -and (Has $r.Out $whyCandidate) -and $r.Starts.Count -eq 0) "packaged shim preserves the refusal before probing: $(Show $r)"

  # ======================================================================= not carried
  $r = Serve @('carries', '-Exe', $stub, '-Bus', '3') $noStart
  Check ($r.Rc -ne 0 -and (Has $r.Out "the profile carries.yaml: $sel is not a setting") -and -not (Has $r.Out "$sel=reference") -and
         @($r.Starts | Where-Object { $_ -like '--config*' }).Count -eq 0) "a profile line naming it is refused:`n$(Show $r)"
  $r = Serve @('alpha', '-Exe', $stub, '-Bus', '3', '-Env', "$sel=candidate") $noStart
  Check ($r.Rc -ne 0 -and (Has $r.Out "-Env: $sel is not a setting") -and @($r.Starts | Where-Object { $_ -like '--config*' }).Count -eq 0) "-Env naming it is refused:`n$(Show $r)"
  WriteText $sf "{`"schema`": 1, `"$sel`": `"candidate`"}"
  $r = Serve @('alpha', '-Exe', $stub, '-Bus', '3') $noStart
  Check ($r.Rc -eq 0 -and $r.Starts.Count -ge 2 -and @($r.Starts | Where-Object { $_ -notlike '* sel=unset' }).Count -eq 0) "a settings.json key is not handed on:`n$(Show $r)"
  Remove-Item -LiteralPath $sf -Force -ErrorAction SilentlyContinue

  # ======================================================================= late
  foreach ($pair in @(@('unset', 'reference'), @('unset', 'candidate'), @('unset', 'bogus'))) {
    $what = "first $($pair[0]), then $($pair[1])"
    $r = Invoke-ManagerFixture $driver @($P, $stub, $pair[0], $pair[1]) @{}
    Check ($r.Rc -eq 0 -and (Has $r.Out 'RESULT first ok') -and (Has $r.Out 'RESULT refused') -and
           (Has $r.Out "$sel changed in this process after the launcher first read it") -and (Has $r.Out 'Nothing more was started') -and
           (Has $r.Out 'then start again') -and $r.Starts.Count -eq 0) "${what}: the card list is refused, no probe started:`n$(Show $r)"
  }
  $r = Invoke-ManagerFixture $driver @($P, $stub, 'unset', 'unset') @{}
  Check ($r.Rc -eq 0 -and (Has $r.Out 'RESULT cards 2') -and $r.Starts.Count -eq 1 -and $r.Starts[0] -eq '--list-cards sel=unset') "unchanged: the card list runs as before:`n$(Show $r)"
  $rules = [ordered]@{ '' = 'ok'; 'reference' = 'other'; 'candidate' = 'other' }
  foreach ($v in @('Reference', 'REFERENCE', ' reference', 'reference ', 'Candidate', 'candidate ', 'ref', 'reference,candidate')) {
    Check ($r.Out.Contains("RESULT rule [$v] other")) "the value '$v' is refused as radiance refuses it, and not repeated:`n$($r.Out)"
  }
  foreach ($v in $rules.Keys) { Check ($r.Out.Contains("RESULT rule [$v] $($rules[$v])")) "the value '$v' is $($rules[$v]):`n$($r.Out)" }

  # ======================================================================= refused probe
  foreach ($c in @(@('-Bus', '3'), @())) {
    $what = $(if ($c.Count) { '-Bus 3' } else { 'no -Bus' })
    $r = Serve (@('alpha', '-Exe', $stub) + $c) ($noStart + @{ STUB_REFUSE = '1' })
    Check ($r.Rc -ne 0 -and (Has $r.Out 'radiance refused to start the card probe (exit 2, nothing written; no card was asked)') -and
           (Has $r.Out 'then start again')) "${what}: a probe radiance refused stops the launch:`n$(Show $r)"
    Check ($r.Starts.Count -eq 1 -and $r.Starts[0] -eq '--list-cards sel=unset') "${what}: nothing after the probe was started:`n$(Show $r)"
  }
  $r = Serve @('-Setup', '-NoPrompt', '-Exe', $stub, '-Bus', '3') @{ STUB_REFUSE = '1' }
  Check ($r.Rc -ne 0 -and (Has $r.Out 'radiance refused to start the card probe (exit 2') -and -not (Test-Path -LiteralPath $sf)) "-Setup stops at a refused probe, nothing written:`n$(Show $r)"

  # ======================================================================= order
  $r = Serve @('alpha', '-Exe', $stub, '-Bus', '3') ($noStart + @{ $sel = 'candidate'; BRILLIANCE_SERVE_TEST_HIP_PROBE = $stalls; BRILLIANCE_SERVE_HIP_TIMEOUT_S = '3' })
  Check ($r.Rc -ne 0 -and (Has $r.Out $whyCandidate) -and -not $r.Stalled -and $r.Starts.Count -eq 0) "the selector before the probe: one that would stall is never started:`n$(Show $r)"
  $r = Serve @('alpha', '-Exe', $stub, '-Bus', '3') ($noStart + @{ $sel = 'candidate'; BRILLIANCE_SERVE_HIP_TIMEOUT_S = 'soon' })
  Check ($r.Rc -ne 0 -and (Has $r.Out $whyCandidate) -and -not (Has $r.Out 'BRILLIANCE_SERVE_HIP_TIMEOUT_S')) "the selector before the probe's time-limit setting:`n$(Show $r)"
  $r = Serve @('alpha', '-Exe', $stub, '-Bus', '3') ($noStart + @{ $sel = $null; BRILLIANCE_SERVE_HIP_TIMEOUT_S = 'soon' })
  Check ($r.Rc -ne 0 -and (Has $r.Out "BRILLIANCE_SERVE_HIP_TIMEOUT_S='soon'") -and (Has $r.Out 'a whole number from 1 to 3600') -and $r.Starts.Count -eq 0) "unset: the time-limit setting refused as before:`n$(Show $r)"
  $r = Serve @('alpha', '-Exe', $stub, '-Device', '7') ($noStart + @{ $sel = $null })
  Check ($r.Rc -ne 0 -and (Has $r.Out 'radiance would see no card here') -and @($r.Starts | Where-Object { $_ -like '--config*' }).Count -eq 0) "unset: the no-card refusal as before:`n$(Show $r)"
} finally {
  [Environment]::SetEnvironmentVariable($sel, $ambient)
  Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
if ($script:checks -eq 0) { Write-Host 'serve_selector_test: no check ran'; exit 1 }
Write-Host "serve_selector_test: $($script:checks - $script:failed) of $($script:checks) checks hold"
if ($script:failed) { exit 1 }
exit 0
