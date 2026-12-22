#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance (discussion #21): settings.ps1's Set-BrlProcessEnv removes a variable for $null and '' in
  Windows PowerShell 5.1 and PowerShell 7 alike, and serve.ps1, settings.ps1 and stop-server.ps1 set
  this process's environment through it (or with a literal value) only. No card, no radiance.
.DESCRIPTION
  PowerShell hands $null to a .NET string parameter as '', and from PowerShell 7.5 (.NET 9)
  [Environment]::SetEnvironmentVariable(name, '', 'Process') keeps the name with an empty value. With
  serve.ps1 clearing HIP_VISIBLE_DEVICES that way, radiance got HIP_VISIBLE_DEVICES= and HIP showed it
  no card. Each case sets a variable, clears it, and checks both this process (Test-Path Env:) and a
  child process (cmd /c set), which is what radiance sees. The lint reads the three scripts for any
  [Environment]::SetEnvironmentVariable(..., 'Process') whose value is not a quoted literal outside the
  helper itself.
  ctest runs it under powershell.exe and, when pwsh is installed, under pwsh too.
  Exit 0 when every check holds, 1 otherwise.
.EXAMPLE
  powershell -File win\tests\process_env_test.ps1
#>
$ErrorActionPreference = 'Stop'
$win = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
. (Join-Path $win 'libexec\settings.ps1')
$script:failed = 0
$script:checks = 0
function Check([bool]$ok, [string]$what) {
  $script:checks++
  if (-not $ok) { $script:failed++; Write-Host "  FAIL $what" }
}
# What a child process is given: cmd's `set NAME` lists every variable starting with NAME, so the
# exact line is looked for.
function Get-ChildView([string]$name) {
  # cmd's own 2>nul: Windows PowerShell 5.1 turns a native stderr line into an error record.
  $lines = @(& "$env:SystemRoot\System32\cmd.exe" /d /c "set $name 2>nul")
  return @($lines | Where-Object { $_ -like "$name=*" })
}

$edition = "$($PSVersionTable.PSEdition) $($PSVersionTable.PSVersion)"
Write-Host "process_env_test: PowerShell $edition, .NET $([Environment]::Version)"
$name = 'BRL_PROCESS_ENV_TEST_' + [Guid]::NewGuid().ToString('N').Substring(0, 8)

foreach ($clear in @(@{ Label = '$null'; Value = $null }, @{ Label = "''"; Value = '' })) {
  Set-BrlProcessEnv $name 'x1'
  Check ([Environment]::GetEnvironmentVariable($name, 'Process') -eq 'x1') "set: $name holds x1"
  Check ((Get-ChildView $name) -contains "$name=x1") "set: a child process sees $name=x1"
  Set-BrlProcessEnv $name $clear.Value
  Check (-not (Test-Path -LiteralPath "Env:$name")) "clear with $($clear.Label): $name is gone from this process"
  Check ($null -eq [Environment]::GetEnvironmentVariable($name, 'Process')) "clear with $($clear.Label): GetEnvironmentVariable is null"
  Check (-not (Get-ChildView $name).Count) "clear with $($clear.Label): a child process has no $name"
}

# Saved-and-restored, as Set-RunEnv and Restore-RunEnv do it: an unset variable stays unset.
$saved = [Environment]::GetEnvironmentVariable($name, 'Process')
Set-BrlProcessEnv $name '3,9'
Set-BrlProcessEnv $name $saved
Check (-not (Test-Path -LiteralPath "Env:$name")) "restore of an unset variable leaves it unset"

# HIP_VISIBLE_DEVICES itself, put back as it was afterwards.
$hipSaved = [Environment]::GetEnvironmentVariable('HIP_VISIBLE_DEVICES', 'Process')
try {
  Set-BrlProcessEnv 'HIP_VISIBLE_DEVICES' '-1'
  Set-BrlProcessEnv 'HIP_VISIBLE_DEVICES' $null
  Check (-not (Get-ChildView 'HIP_VISIBLE_DEVICES').Count) 'HIP_VISIBLE_DEVICES cleared: a child process has none (not HIP_VISIBLE_DEVICES=)'
} finally { Set-BrlProcessEnv 'HIP_VISIBLE_DEVICES' $hipSaved }

# The lint: a Process-scope set whose value is not a quoted literal goes through the helper.
foreach ($rel in @('serve.ps1', 'libexec\settings.ps1', 'tools\stop-server.ps1', 'rdna4\validate-rdna4.ps1')) {
  $path = Join-Path $win $rel
  $n = 0
  foreach ($line in [IO.File]::ReadAllLines($path)) {
    $n++
    if ($line -notmatch "\[Environment\]::SetEnvironmentVariable\(([^,]+),\s*([^,]+),\s*'Process'\)") { continue }
    $value = $Matches[2].Trim()
    if ($value -match "^'[^']+'$") { continue }                   # a non-empty literal
    if ($value -eq '[NullString]::Value') { continue }            # the removal itself
    if ($line -match '^\s*else \{ \[Environment\]::SetEnvironmentVariable\(\$Name, \[string\]\$Value') { continue }   # the helper
    if ($rel -eq 'tools\stop-server.ps1' -and $line -match '^\s*if \(\$savedZone\)') { continue }                  # guarded: set only
    Check $false "${rel}:${n}: SetEnvironmentVariable with value ${value}: use Set-BrlProcessEnv (an empty value stays set under PowerShell 7.5)"
  }
}

if ($script:failed) {
  Write-Host "process_env_test: $($script:failed) of $($script:checks) checks failed ($edition)"
  exit 1
}
Write-Host "process_env_test: all $($script:checks) checks passed ($edition)"
exit 0
