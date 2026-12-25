#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance (issue #22): tools\validate-rdna4.ps1's and serve.ps1 -Setup's (win\libexec\settings.ps1)
  reading of a card's PCI bus in any Windows language, and the validation report's server-log
  excerpts. No card, no server, no package: the functions are taken out of the two scripts by the
  PowerShell parser and run on made-up input.
.DESCRIPTION
  ctest runs it (win\tests\CMakeLists.txt). The case: negbie's German Windows writes
  DEVPKEY_Device_LocationInfo as "PCI-Bus 3, ...", which '^PCI bus (\d+),' did not match, so the
  report said "Card VRAM: not reported"; and the excerpt filter '... |W |E ', matched without case,
  took any line holding "w " or "e ", while the "E KV pool: ..." line that stopped the start sat
  before the 100-line STARTUP REPORT, out of the log's tail. The live part reads every display
  adapter's DEVPKEY_Device_BusNumber and checks it against its location text. Exit 0 when every
  check holds, 1 otherwise (each failure printed).
#>
$ErrorActionPreference = 'Stop'
$script:failed = 0
$script:checks = 0
function Check([bool]$ok, [string]$what) {
  $script:checks++
  if (-not $ok) { $script:failed++; Write-Host "  FAIL $what" }
}
# The named functions of a script, defined here without running the script.
function Import-Functions([string]$path, [string[]]$names) {
  $tokens = $null; $errs = $null
  $ast = [System.Management.Automation.Language.Parser]::ParseFile($path, [ref]$tokens, [ref]$errs)
  if ($errs.Count) { throw "$path does not parse: $($errs[0].Message)" }
  foreach ($n in $names) {
    $f = $ast.Find({ param($a) $a -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $a.Name -eq $n }, $true)
    if (-not $f) { throw "$path has no function $n" }
    . ([scriptblock]::Create($f.Extent.Text))
    Set-Item -Path "function:script:$n" -Value (Get-Item "function:$n").ScriptBlock
  }
}
$validate = (Resolve-Path (Join-Path $PSScriptRoot '..\rdna4\validate-rdna4.ps1')).Path
$settings = (Resolve-Path (Join-Path $PSScriptRoot '..\libexec\settings.ps1')).Path
Import-Functions $validate @('ConvertFrom-PciLocation', 'Get-PciBusNumber', 'Get-Problems', 'Get-DeviceFailures', 'Get-KernelTargets')
Import-Functions $settings @('ConvertFrom-BrlPciLocation', 'Get-BrlPciBus')

# Issue 58 was invisible when the local GPU was gfx1201.
$info = @'
   1 ktqi             0.4.0    kernels         28 kernel(s), 17 schema(s), built for gfx1201 gfx1200
   2 libavx           0.1.0    kernels        387 kernel(s), 387 schema(s), built for host
   4 libr4d_bailing   0.2.0    kernels          2 kernel(s), 2 schema(s), built for gfx1201
   5 spechub          0.1.0    kernels          8 kernel(s), 4 schema(s), built for gfx1201,gfx1200
'@
$chips = @('gfx1201', 'gfx1200')
$rows = @(Get-KernelTargets $info $chips)
$bad = @($rows | Where-Object { $_.Missing.Count })
Check ($rows.Count -eq 4 -and $bad.Count -eq 1) 'expected one incomplete dual-chip declaration'
Check ($bad[0].Name -eq 'libr4d_bailing' -and ($bad[0].Missing -join ',') -eq 'gfx1200') 'missing gfx1200 overlooked'
$fixed = $info.Replace('2 schema(s), built for gfx1201', '2 schema(s), built for gfx1201 gfx1200')
Check (@(Get-KernelTargets $fixed $chips | Where-Object { $_.Missing.Count }).Count -eq 0) 'dual target declaration rejected'

# An early failure and an exception, both outside the last 25 lines.
$deviceLog = "  FAIL copy_case`r`n    device_test.cpp:42: wrong bytes`r`n  FAIL event_case`n    exception: error`n" + ("  PASS later`n" * 40)
$failures = Get-DeviceFailures $deviceLog
Check ($failures -cmatch 'FAIL copy_case' -and $failures.Contains('wrong bytes')) 'missing early assertion'
Check ($failures -cmatch 'FAIL event_case' -and $failures.Contains('exception: error')) 'missing exception'
Check (!$failures.Contains('PASS later')) 'passing cases in the failure excerpt'
Check ((Get-DeviceFailures "  PASS no_failures`n") -eq '') 'extra excerpt on success'

# ---- the location text in several Windows languages
$spellings = [ordered]@{
  'PCI bus 3, device 0, function 0'           = 3     # English
  ('PCI-Bus 3, Ger' + [char]0xE4 + 't 0, Funktion 0') = 3     # German (issue #22)
  ('Bus PCI 33, p' + [char]0xE9 + 'riph' + [char]0xE9 + 'rique 0, fonction 0') = 33   # French
  'PCI bus 32, device 0, function 0'          = 32
  'Bus PCI 9, dispositivo 0, funzione 0'      = 9     # Italian
  'pci-bus 6, device 0'                       = 6
  ''                                          = -1
  'Internal device'                           = -1
}
foreach ($k in $spellings.Keys) {
  $want = $spellings[$k]
  $a = ConvertFrom-PciLocation $k
  $b = ConvertFrom-BrlPciLocation $k
  Check ($a -eq $want) "validate-rdna4: '$k' read as bus $a, not $want"
  Check ($b -eq $want) "settings.ps1: '$k' read as bus $b, not $want"
}

# ---- the excerpts: case-sensitive level prefixes, and the errors before a long startup report
$log = New-Object System.Collections.Generic.List[string]
$log.Add('serve: 2026-12-13 5:00:00 AM D:\Apps\Brilliance 2\bin\radiance.exe --config profiles\minicpm5-2b-1card.yaml')
$log.Add('device: card 0 (0000:03:00.0) RX 9070 XT')
$log.Add('W kv: a warning before the error')
$log.Add('E KV pool: the carve reserved 11.75 GiB of address space and the card would not back it')
$log.Add('the tokenizer has a vocabulary of 151643 tokens')        # "e " and "w " in lower case
$log.Add('we see e and w inside words: none of these is a level')
$log.Add('STARTUP REPORT')
for ($i = 0; $i -lt 100; $i++) { $log.Add("  report line ${i}: the value of the setting here") }
$log.Add('E startup stopped: out of memory (the reason is said above the startup report)')
$text = $log -join "`n"
$p = Get-Problems $text
$pl = @($p -split "`n")
Check ($pl.Count -eq 3) "Get-Problems gave $($pl.Count) line(s), not 3: $p"
Check ($pl[0] -ceq 'W kv: a warning before the error') "Get-Problems' first line: $($pl[0])"
Check ($pl[1] -clike 'E KV pool:*') "the KV pool error is not in the excerpt: $p"
Check ($pl[2] -clike 'E startup stopped:*') "the final error is not in the excerpt: $p"
# The old filter took the lower-case lines; the new one does not.
$old = @($log | Where-Object { $_ -match '^serve:|device|kernel plugin|model |listening|warn|W |E ' })
$new = @($log | Where-Object { $_ -cmatch '^serve:|^[WE] ' -or $_ -match 'device|kernel plugin|model |listening' })
Check ($old.Count -gt 40) "the old filter matched only $($old.Count) lines (the case it fixes)"
Check (@($old | Select-Object -First 40) -notcontains $log[$log.Count - 1]) 'the old filter reached the final error in its first 40'
Check ($new.Count -eq 5) "the new filter matched $($new.Count) lines, not 5: $($new -join ' | ')"
Check ($new -contains $log[3]) 'the new filter misses the KV pool error'
Check ($new -notcontains $log[4]) 'the new filter takes a line with a lower-case "e "'
# Errors first when there are more lines than the excerpt holds; log order kept.
$many = New-Object System.Collections.Generic.List[string]
for ($i = 0; $i -lt 80; $i++) { $many.Add("W warning $i") }
$many.Insert(10, 'E an early error')
$q = @((Get-Problems ($many -join "`n") 20) -split "`n")
Check ($q.Count -eq 20) "Get-Problems with 20 kept $($q.Count)"
Check ($q[0] -ceq 'E an early error') "the early error is not kept first: $($q[0])"
Check ($q[19] -ceq 'W warning 79') "the latest warning is not last: $($q[19])"
Check ((Get-Problems '') -eq '') 'an empty log gives an excerpt'

# ---- live: every display adapter's bus from DEVPKEY_Device_BusNumber agrees with its location text
$adapters = @()
try { $adapters = @(Get-PnpDevice -Class Display -PresentOnly -ErrorAction Stop) } catch { }
foreach ($d in $adapters) {
  $loc = "$((Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName DEVPKEY_Device_LocationInfo -ErrorAction SilentlyContinue).Data)"
  $fromText = ConvertFrom-PciLocation $loc
  $bus = Get-PciBusNumber $d.InstanceId
  Check ($bus -eq (Get-BrlPciBus $d.InstanceId)) "$($d.FriendlyName): the two scripts disagree"
  if ($fromText -ge 0) { Check ($bus -eq $fromText) "$($d.FriendlyName): BusNumber $bus, location '$loc'" }
  Write-Host "  $($d.FriendlyName): PCI bus $bus ($loc)"
}

Write-Host "rdna4_validate_test: $($script:checks - $script:failed)/$($script:checks) checks passed"
if ($script:failed) { exit 1 }
exit 0
