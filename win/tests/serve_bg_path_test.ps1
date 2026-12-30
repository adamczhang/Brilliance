#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: win\tools\serve-bg.ps1 refuses a bin, profile or log path that holds '!' or '%' before it
  starts anything. Both the packaged Python command and its compatibility shim use the guard.
.DESCRIPTION
  A CPU stand-in is copied to <folder>\bin\radiance.exe: Windows' whoami.exe, which would exit at once
  if it were ever started. Each case checks the exit code 2, the plain refusal line (the one
  win\dashboard\load_failures.py maps for the Desktop), that no log was written and that no radiance.exe
  ran from the folder. A folder without '!' or '%' and with no radiance.exe is the control: serve-bg gets
  past the check there, finds nothing to run, and reports that radiance did not start (exit
  1, not the refusal). Nothing named radiance.exe ever runs.
  Exit 0 when every check holds, 1 otherwise.
.EXAMPLE
  powershell -File win\tests\serve_bg_path_test.ps1
#>
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'serve_fixture.ps1')
$base = if ($env:RAD_TEST_TMPDIR) { $env:RAD_TEST_TMPDIR } else { [IO.Path]::GetTempPath() }
$root = Join-Path $base ("serve-bg-path-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
$package = Join-Path $root 'packaged server'
$bg = Join-Path $package 'tools\serve-bg.ps1'
$script:failed = 0
$script:checks = 0
function Check([bool]$ok, [string]$what) {
  $script:checks++
  if (-not $ok) { $script:failed++; Write-Host "  FAIL $what" }
}
function New-Package([string]$name) {
  $dir = Join-Path $root $name
  New-Item -ItemType Directory -Force -Path (Join-Path $dir 'bin'), (Join-Path $dir 'profiles') | Out-Null
  Copy-Item -LiteralPath "$env:SystemRoot\System32\whoami.exe" -Destination (Join-Path $dir 'bin\radiance.exe')
  [IO.File]::WriteAllText((Join-Path $dir 'profiles\p.yaml'), "model: none`n")
  return $dir
}
function Invoke-Bg([string]$dir, [string]$log, [switch]$Shim) {
  $cli = Join-Path $package 'runtime\python\python.exe'
  $prefix = @('-I', '-B', (Join-Path $package 'engine\manage.py'), 'background')
  if ($Shim) {
    $cli = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
    $prefix = @('-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', $bg)
  }
  $ErrorActionPreference = 'Continue'
  $out = & $cli @prefix -Bin (Join-Path $dir 'bin') `
    -Config (Join-Path $dir 'profiles\p.yaml') -Log $log 2>&1 | ForEach-Object { "$_" }
  $code = $LASTEXITCODE
  $ErrorActionPreference = 'Stop'
  return @{ Code = $code; Out = ($out -join "`n") }
}
try {
  Install-ServeFixture $package
  New-Item -ItemType Directory -Force -Path (Split-Path -Parent $bg) | Out-Null
  Copy-Item -LiteralPath (Join-Path $PSScriptRoot '..\tools\serve-bg.ps1') -Destination $bg
  $refusal = "serve-bg: stopped: Brilliance can't start from a folder whose path contains ! or %"
  foreach ($name in 'Brilliance!', 'Brilliance%TEMP%', 'Bril%liance') {
    $dir = New-Package $name
    $log = Join-Path $dir 'logs\serve.log'
    $r = Invoke-Bg $dir $log
    Check ($r.Code -eq 2) "${name}: exit 2 (got $($r.Code); $($r.Out))"
    Check ($r.Out -like "*$refusal*Move or rename the folder.*") "${name}: the refusal line ($($r.Out))"
    Check (-not (Test-Path -LiteralPath $log)) "${name}: no log written"
    Check (-not (Test-Path -LiteralPath (Join-Path $dir 'logs'))) "${name}: no log folder made"
    $ran = @(Get-CimInstance Win32_Process -Filter "Name='radiance.exe'" -ErrorAction SilentlyContinue |
      Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($dir, [StringComparison]::OrdinalIgnoreCase) })
    Check ($ran.Count -eq 0) "${name}: no radiance.exe started"
  }
  # A plain package folder, with only the log path holding '!': refused the same way.
  $plain = New-Package 'Brilliance'
  $r = Invoke-Bg $plain (Join-Path $root 'logs!\serve.log') -Shim
  Check ($r.Code -eq 2 -and $r.Out -like "*$refusal*") "log path with '!': refused ($($r.Code); $($r.Out))"
  # The control: no '!' or '%' anywhere, so the check passes and serve-bg goes on to its start; with the
  # stand-in removed, serve-bg says radiance did not start.
  Remove-Item -LiteralPath (Join-Path $plain 'bin\radiance.exe')
  $log = Join-Path $plain 'logs\serve.log'
  $r = Invoke-Bg $plain $log
  Check ($r.Code -eq 1 -and $r.Out -notlike "*$refusal*") "plain folder: not refused ($($r.Code); $($r.Out))"
  Check ($r.Out -like '*radiance did not start*') "plain folder: serve-bg went on to the start ($($r.Out))"
  Check (Test-Path -LiteralPath $log) "plain folder: the start's log was written"
  # An updated installation exposes tools at the root and the runtime under current.
  $updated = Join-Path $root 'updated'
  Install-ServeFixture (Join-Path $updated 'current')
  New-Item -ItemType Directory -Path "$updated\tools" | Out-Null
  Copy-Item -LiteralPath $bg -Destination "$updated\tools"
  $bg = "$updated\tools\serve-bg.ps1"
  $r = Invoke-Bg $plain (Join-Path $root 'logs!\serve.log') -Shim
  Check ($r.Code -eq 2 -and $r.Out -like "*$refusal*") "updated package shim: $($r.Out)"
  # The active Python installation does not need any PowerShell scripts.
  # An older installation with a shim must not win while current exists.
  $cmd = Join-Path $updated 'Brilliance Server.cmd'
  Copy-Item -LiteralPath (Join-Path $PSScriptRoot '..\app\Brilliance Server.cmd') -Destination $cmd
  New-Item -ItemType Directory -Path "$updated\current.old\engine" -Force | Out-Null
  New-Item -ItemType File -Path "$updated\current.old\serve.ps1", "$updated\current.old\engine\forward.ps1" | Out-Null
  Remove-Item -LiteralPath "$updated\current\serve.ps1", "$updated\current\engine\forward.ps1"
  $response = & $cmd -Show
  Check ($LASTEXITCODE -eq 0 -and ($response -join ' ') -like '*setup: settings file*') 'CMD uses the active manager without a PowerShell shim'
  $r = Invoke-Bg $plain (Join-Path $root 'logs!\serve.log') -Shim
  Check ($r.Code -ne 0 -and $r.Out -like '*-Recovery -Repair*') 'missing active shim cannot redirect to current.old'
} finally {
  Remove-Item -LiteralPath $root -Recurse -Force -ErrorAction SilentlyContinue
}
if ($script:failed) { Write-Host "serve_bg_path_test: $($script:failed) of $($script:checks) checks failed"; exit 1 }
Write-Host "serve_bg_path_test: all $($script:checks) checks passed"
exit 0
