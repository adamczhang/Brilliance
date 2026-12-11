#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: radiance's own subcommands for what the scripts compiled into PowerShell before
  (issue #7): --send-ctrl-break (tools\stop-server.ps1), --list-cards (serve.ps1 -Bus) and the
  command line --service-config takes (serve.ps1 -Install; serve_service_test asks the SCM).
.DESCRIPTION
  ctest runs it (win\tests\CMakeLists.txt) with the build tree's radiance.exe:
    powershell -File win\tests\radiance_subcommands_test.ps1 -Exe build-win\hip\bin\radiance.exe
  No card: --list-cards runs with HIP_VISIBLE_DEVICES=-1 (count 0), or says a build has no HIP. The
  Ctrl-Break goes to a stand-in in a hidden console of its own (python.exe with a SIGBREAK handler;
  that case is skipped without Python), through stop-server.ps1 as an operator runs it. Nothing is
  ever ended by force: a stand-in that does not stop is reported, and waited for at the end.
  Exit 0 when every check holds, 1 otherwise.
#>
param([Parameter(Mandatory)][string]$Exe)
$ErrorActionPreference = 'Stop'
$Exe = (Resolve-Path -LiteralPath $Exe).Path
$stop = (Resolve-Path (Join-Path $PSScriptRoot '..\tools\stop-server.ps1')).Path
$script:failed = 0
$script:checks = 0
function Check([bool]$ok, [string]$what) {
  $script:checks++
  if (-not $ok) { $script:failed++; Write-Host "  FAIL $what" }
}
function Has([string]$text, [string]$part) { return $text.Contains($part) }
# radiance with these arguments: its output (stdout and stderr, one string) and exit code.
function Rad([string[]]$a, [hashtable]$envSet = @{}) {
  $saved = @{}
  foreach ($k in $envSet.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $envSet[$k]) }
  try {
    $ErrorActionPreference = 'Continue'
    $o = & $Exe @a 2>&1 | ForEach-Object { "$_" }
    return [pscustomobject]@{ Out = ($o -join "`n"); Rc = $LASTEXITCODE }
  } finally {
    $ErrorActionPreference = 'Stop'
    foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
  }
}
# A process id that is not running: one that has just exited.
function Dead-Pid {
  $p = Start-Process -FilePath (Join-Path $env:SystemRoot 'System32\cmd.exe') -ArgumentList '/c', 'exit 0' -WindowStyle Hidden -PassThru -Wait
  return $p.Id
}

$tmp = Join-Path ([IO.Path]::GetTempPath()) ("brl-subcommands-test-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory $tmp | Out-Null
$stub = $null
try {
  # ======================================================================= --list-cards
  $noCard = @{ HIP_VISIBLE_DEVICES = '-1' }
  $r = Rad @('--list-cards') $noCard
  $hip = Has $r.Out 'count 0'
  Check ($r.Rc -eq 0 -and ($hip -or (Has $r.Out 'error no HIP runtime in this build'))) "--list-cards with no card shown: count 0 (or a build without HIP says so):`n$($r.Out)"
  Check (-not (Has $r.Out 'device:') -and -not (Has $r.Out 'radiance takes its settings')) "--list-cards prints its lines only, no engine start:`n$($r.Out)"
  $out = Join-Path $tmp 'cards one.txt'
  $r = Rad @('--list-cards', '--out', $out, '--for-pid', "$PID") $noCard
  $text = if (Test-Path -LiteralPath $out) { [IO.File]::ReadAllText($out) } else { '' }
  Check ($r.Rc -eq 0 -and ($text -match '^(count 0|error no HIP runtime in this build)\r?\n$') -and -not (Test-Path -LiteralPath "$out.part")) "--list-cards --out FILE --for-pid (alive): the answer in FILE, no .part:`n$($r.Out)`n[$text]"
  $gone = Join-Path $tmp 'cards gone.txt'
  $r = Rad @('--list-cards', '--out', $gone, '--for-pid', "$(Dead-Pid)") $noCard
  Check ($r.Rc -eq 0 -and -not (Test-Path -LiteralPath $gone) -and -not (Test-Path -LiteralPath "$gone.part")) "--list-cards for a process that has gone: nothing left behind:`n$($r.Out)"
  foreach ($bad in @(@('--list-cards', '--json'), @('--list-cards', '--for-pid', "$PID"), @('--list-cards', '--out'), @('--list-cards', '--out', $out, '--for-pid', 'x'))) {
    $r = Rad $bad $noCard
    Check ($r.Rc -eq 2 -and (Has $r.Out 'usage: radiance --list-cards')) "$($bad -join ' '): refused with the usage:`n$($r.Out)"
  }

  # A desktop estimate rejects an unsafe profile before opening HIP. The single mask token
  # resolves to no installed card even if a regression moves validation after enumeration.
  $planModel = Join-Path $tmp 'estimate.rad'
  [IO.File]::WriteAllText($planModel, 'RAD1')
  $planConfig = Join-Path $tmp 'estimate.yaml'
  $planBase = Join-Path $tmp 'plan'
  $planEnv = @{ HIP_VISIBLE_DEVICES = '999'; BRILLIANCE_DEVICE = $null; BRILLIANCE_PPC = $null
                BRILLIANCE_MODEL_PLAN_ONLY = $null; BRILLIANCE_PLAN_FIGURES = $planBase }
  $localModel = $planModel.Replace('\', '/')
  [IO.File]::WriteAllText($planConfig, "models:`n  test:`n    model: '$localModel'`n    tp: 1`n    preload: false`n")
  $r = Rad @('--estimate-gpu-memory', '3', '--config', $planConfig) $planEnv
  Check ($r.Rc -eq 2 -and (Has $r.Out 'preloads its local model') -and -not (Test-Path "$planBase.rank0.json")) "estimate refuses preload:false before plan or listener:`n$($r.Out)"
  $r = Rad @('--estimate-gpu-memory', '3', '--config', $planConfig, '--ppc-rank', '0') $planEnv
  Check ($r.Rc -eq 2 -and (Has $r.Out 'usage: radiance --estimate-gpu-memory')) "estimate cannot fall through to another CLI shape:`n$($r.Out)"
  [IO.File]::WriteAllText($planConfig, "models:`n  test:`n    model: 'org/not-local'`n    tp: 1`n")
  $r = Rad @('--estimate-gpu-memory', '3', '--config', $planConfig) $planEnv
  Check ($r.Rc -eq 2 -and (Has $r.Out 'requires an existing local model')) "estimate refuses a repo before fetch or listener:`n$($r.Out)"
  [IO.File]::WriteAllText($planConfig, "models: [bad`n")
  $r = Rad @('--estimate-gpu-memory', '3', '--config', $planConfig) $planEnv
  Check ($r.Rc -eq 2 -and -not (Test-Path "$planBase.rank0.json")) "estimate refuses malformed YAML:`n$($r.Out)"

  # ======================================================================= --send-ctrl-break
  foreach ($bad in @(@('--send-ctrl-break'), @('--send-ctrl-break', 'x'), @('--send-ctrl-break', '0'), @('--send-ctrl-break', '-5'), @('--send-ctrl-break', '12', '13'))) {
    $r = Rad $bad
    Check ($r.Rc -eq 1 -and (Has $r.Out 'usage: radiance --send-ctrl-break PID')) "$($bad -join ' '): exit 1 with the usage:`n$($r.Out)"
  }
  # A process that is not running has no console to attach to: 2, and nothing sent. In a hidden
  # console of its own, as stop-server.ps1 runs it (it leaves that console, not this one).
  $p = Start-Process -FilePath $Exe -ArgumentList "--send-ctrl-break $(Dead-Pid)" -WindowStyle Hidden -PassThru -Wait
  Check ($p.ExitCode -eq 2) "--send-ctrl-break to a process that has gone: exit 2 (got $($p.ExitCode))"

  # stop-server.ps1 with -Exe of a radiance that does not take it (an older build refuses the flag
  # with 2): said, and nothing sent.
  $old = Join-Path $tmp 'old-radiance.cmd'
  [IO.File]::WriteAllText($old, "@exit /b 2`r`n")

  $py = Get-Command python.exe -ErrorAction SilentlyContinue | Select-Object -First 1
  if (-not $py) {
    Write-Host '  (no python.exe for the Ctrl-Break stand-in: the stop-server.ps1 cases are skipped)'
  } else {
    # The stand-in: a console process that takes Ctrl-Break (SIGBREAK) as the engine does, writes
    # what it got and exits 0. In a hidden console of its own, as serve-bg.ps1 starts a server.
    $marker = Join-Path $tmp 'got.txt'
    $ready = Join-Path $tmp 'ready.txt'
    $stubPy = Join-Path $tmp 'stub.py'
    [IO.File]::WriteAllText($stubPy, (@(
      'import signal, sys, time',
      'marker, ready = sys.argv[1], sys.argv[2]',
      'def on_break(sig, frame):',
      '    open(marker, "w").write("SIGBREAK\n")',
      '    sys.exit(0)',
      'signal.signal(signal.SIGBREAK, on_break)',
      'open(ready, "w").write("ready\n")',
      'for _ in range(1200):',
      '    time.sleep(0.05)',
      'sys.exit(7)') -join "`n") + "`n")
    $stub = Start-Process -FilePath $py.Source -ArgumentList '-I', "`"$stubPy`"", "`"$marker`"", "`"$ready`"" `
      -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $tmp 'stub.stdout') `
      -RedirectStandardError (Join-Path $tmp 'stub.stderr')
    # Keep a process handle while the stand-in is alive so its exit code remains available.
    $null = $stub.Handle
    for ($i = 0; $i -lt 100 -and -not (Test-Path -LiteralPath $ready); $i++) { Start-Sleep -Milliseconds 100 }
    Check (Test-Path -LiteralPath $ready) 'the stand-in is up'

    $ErrorActionPreference = 'Continue'
    $o = (& powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $stop -ProcessId $stub.Id -WaitS 20 -Exe $old 2>&1 | ForEach-Object { "$_" }) -join "`n"
    $rc = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    Check ($rc -eq 1 -and (Has $o 'no radiance.exe that takes --send-ctrl-break') -and (Has $o 'Nothing was sent') -and -not $stub.HasExited -and
           -not (Test-Path -LiteralPath $marker)) "stop-server.ps1 with a radiance that does not take --send-ctrl-break: said, nothing sent (exit $rc):`n$o"

    $ErrorActionPreference = 'Continue'
    $o = (& powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $stop -ProcessId $stub.Id -WaitS 20 -Exe $Exe 2>&1 | ForEach-Object { "$_" }) -join "`n"
    $rc = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    Check ($rc -eq 0 -and (Has $o "stop: Ctrl-Break to $($stub.Id)'s console (radiance --send-ctrl-break") -and (Has $o "stop: $($stub.Id) exited in")) "stop-server.ps1: Ctrl-Break through radiance, and the stand-in exits (exit $rc):`n$o"
    $exited = $stub.WaitForExit(5000)
    $got = if (Test-Path -LiteralPath $marker) { [IO.File]::ReadAllText($marker).Trim() } else { '' }
    Check ($got -eq 'SIGBREAK' -and $exited -and $stub.ExitCode -eq 0) "the stand-in took a Ctrl-Break (SIGBREAK) and exited 0 (got '$got', exit $(if ($exited) { $stub.ExitCode } else { 'still running' }))"

    $ErrorActionPreference = 'Continue'
    $o = (& powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $stop -ProcessId $stub.Id -Exe $Exe 2>&1 | ForEach-Object { "$_" }) -join "`n"
    $rc = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    Check ($rc -eq 0 -and (Has $o "stop: $($stub.Id) is not running")) "stop-server.ps1 for a process that has gone: nothing to do (exit $rc):`n$o"
  }
} finally {
  # Never ended by force: a stand-in still running ends by itself within a minute.
  if ($stub -and -not $stub.HasExited) {
    Write-Host "  the stand-in (pid $($stub.Id)) is still running; waiting for it to end by itself"
    $stub.WaitForExit(70000) | Out-Null
  }
  Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
Write-Host "radiance_subcommands_test: $($script:checks - $script:failed) of $($script:checks) checks hold"
if ($script:failed) { exit 1 }
exit 0
