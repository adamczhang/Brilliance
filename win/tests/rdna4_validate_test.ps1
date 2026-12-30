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

# Exercise the split provider without launching rad-info. The workspace has
# only the Server receipt. Mock its file checks and the child process locally.
Import-Functions $validate @('Get-KtqTargetProblem')
& {
  $Pkg = Join-Path $PSScriptRoot 'Fake package'
  $BinDir = Join-Path $Pkg 'bin'
  $Out = Join-Path $Pkg 'logs'
  $Home_ = Join-Path $Pkg 'share\radiance'
  $provider = Join-Path $Pkg 'share\radiance-ktq'
  $server = Join-Path $Pkg 'components\server\MANIFEST.json'
  $script:Facts = [ordered]@{}
  $fakeFiles = @($server, "$provider\kernels\ktqi.dll", "$provider\kernels\libr4d_museglimmer.dll")
  $receiptJson = '{"paths":["share/radiance-ktq/kernels/ktqi.dll","share/radiance-ktq/kernels/libr4d_museglimmer.dll"]}'
  $calls = New-Object System.Collections.ArrayList
  function Test-Path($LiteralPath, $PathType) { return $fakeFiles -contains $LiteralPath }
  function Read-Log($file) { if ($file -eq $server) { return $receiptJson }; return $fakeListing }
  function Add-Excerpt($title, $text) { }
  function Invoke-Step($exe, $argv, $file, $envs) {
    [void]$calls.Add($envs)
    Check ($exe -eq "$BinDir\rad-info.exe" -and $file -eq "$Out\target-ktq.log") 'wrong KTQ executable or log'
    Check (($argv -join '|') -eq "--plugins|--home|$provider;$Home_") 'KTQ must use both homes and no model'
    return $fakeExit
  }
  $stockRow = "   6 libr4d 0.5.0 kernels 651 kernel(s), 200 schema(s), built for gfx1201 gfx1200`r`n     $Home_/kernels/libr4d.dll"
  $ktqiRow = "   0 ktqi 0.4.0 kernels 32 kernel(s), 18 schema(s), built for gfx1201 gfx1200`r`n     $provider/kernels/ktqi.dll"
  $deltaRow = "   4 libr4d_museglimmer 0.2.0 kernels 55 kernel(s), 18 schema(s), built for gfx1201,gfx1200`r`n     $provider/kernels/libr4d_museglimmer.dll"
  $good = "1 visible device(s) [0:gfx1201]`r`n$ktqiRow`r`n$deltaRow`r`n$stockRow`r`n"
  $fakeExit = 0
  $fakeListing = $good
  function Get-ProbeProblem { Get-KtqTargetProblem $null $stockRow $chips 'gfx1201' '3' }
  Check (!(Get-ProbeProblem)) 'headless workspace rejected'
  Check ($calls.Count -eq 1 -and $calls[0].HIP_VISIBLE_DEVICES -eq '3' -and
         $calls[0].RADIANCE_HOME -eq "$provider;$Home_" -and
         ($calls[0].RADIANCE_KERNELS -split ',') -contains 'libr4d_museglimmer') 'wrong KTQ card or kernel search'
  Check (($script:Facts.Values -join ' ') -match 'ktqi=gfx1201 gfx1200') 'missing KTQ target evidence'
  foreach ($case in @(
    @($good.Replace($ktqiRow, ''), 'expected one ktqi'),
    @($good.Replace($deltaRow, ''), 'expected one libr4d_museglimmer'),
    @($good.Replace('gfx1201,gfx1200', 'gfx1201'), 'libr4d_museglimmer.*missing gfx1200'),
    @($good.Replace("$provider/kernels/ktqi", "$Home_/kernels/ktqi"), 'ktqi did not register'),
    @($good.Replace("$Home_/kernels/libr4d", "$provider/kernels/libr4d"), 'did not register libr4d'),
    @($good.Replace('[0:gfx1201]', '[0:gfx1200]'), 'same single'),
    @($good.Replace('1 visible', '2 visible'), 'same single'),
    @($good.Replace('32 kernel', '0 kernel'), 'no usable GPU'),
    @($good.Replace('gfx1201 gfx1200', 'host'), 'no usable GPU'),
    @($good.Replace('gfx1201 gfx1200', 'anything'), 'no usable GPU'),
    @(($good + "W kernel plugin 'ktqi' has no device code for device 0"), 'no usable GPU')
  )) {
    $fakeListing = $case[0]
    Check ((Get-ProbeProblem) -match $case[1]) "KTQ failure did not identify $($case[1])"
  }
  $fakeListing = $good
  $fakeExit = 9
  Check ((Get-ProbeProblem) -match 'rad-info exit 9') 'ignored failed KTQ probe'
  $fakeFiles += "$Home_\kernels\ktqi.dll"
  Check ((Get-ProbeProblem) -match 'unexpected ktqi.dll') 'accepted a shadow copy in stock'
  $fakeFiles = @($server)
  Check ((Get-ProbeProblem) -match 'missing share/radiance-ktq/kernels/ktqi.dll') 'missing provider silently skipped'
  $fakeFiles = @()
  $calls.Clear()
  $workspace = @{schema='brilliance.validation.v1'}
  Check ((Get-KtqTargetProblem $workspace $stockRow $chips 'gfx1201' '3') -match 'missing components/server') 'missing workspace receipt treated as legacy'
  $splitPackage = '{"components":{"schema":2},"files":{"share/radiance-ktq/kernels/ktqi.dll":"hash"}}' | ConvertFrom-Json
  Check ((Get-KtqTargetProblem $splitPackage $stockRow $chips 'gfx1201' '3') -match 'missing share/radiance-ktq') 'missing split home treated as legacy'
  $old = '{"files":{"share/radiance/kernels/ktqi.dll":"hash"}}' | ConvertFrom-Json
  $combined = $ktqiRow.Replace($provider, $Home_)
  Check (!(Get-KtqTargetProblem $old $combined $chips 'gfx1201' '3')) 'legacy combined provider rejected'
  Check ((Get-KtqTargetProblem $old $stockRow $chips 'gfx1201' '3') -match 'expected one ktqi') 'legacy KTQ disappeared'
  Check (!(Get-KtqTargetProblem $null $stockRow $chips 'gfx1201' '3')) 'legacy stock-only package rejected'
  Check ($calls.Count -eq 0) 'legacy package probed twice'
}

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

# Exercise the real launch, environment restoration, HTTP calls and stop gate with no child,
# files, listener or device. Keep all OS and HTTP doubles local to this block.
& {
  Import-Functions $validate @('Invoke-ModelChecks', 'Test-ModelServe', 'Stop-ModelServe',
    'Invoke-Step', 'Set-BrlProcessEnv', 'Add-Result', 'Add-Excerpt', 'Get-Tail', 'Say', 'Add-Scrub', 'Protect-Text')
  $Pkg = $PSScriptRoot
  # A checkout directory can contain either log marker.
  $Out = Join-Path $PSScriptRoot 'serve-start-stop'
  $Port = 8123
  $pick = @{ Bus = 3 }
  $card = @{ VramGiB = 16 }
  $os = @{ TotalVisibleMemorySize = 32MB }  # KiB, as reported by Win32_OperatingSystem
  $StepTimeoutMin = 1
  $Qwen4Model = 'second.rad'
  $ScrubPatterns = @()
  function Get-NetTCPConnection { }
  function Test-Path { return $false }  # no .stderr file
  function Start-Sleep { if ($run.starts -gt $run.stops) { throw 'unexpected readiness retry' } }
  function Get-Process { if ($case -eq 'alive' -or $run.starts -gt $run.stops) { return $true } }
  function Read-Log([string]$path) {
    $leaf = [IO.Path]::GetFileName($path)
    if ($leaf -like 'serve-start*.log') { return '12345' }
    if ($leaf -like 'stop*.log') { return 'stop diagnostic' }
    if ($case -eq 'badLog') { return "radiance exit status 0`nmore output" }
    return "radiance exit status 0`r`n"
  }
  function Check-Restored {
    Check ($env:RADIANCE_API_KEY -ceq 'caller' -and $env:BRILLIANCE_NO_UPDATE_CHECK -ceq '0' -and
           $env:HIP_VISIBLE_DEVICES -ceq '9') "$case restored caller environment"
  }
  function Start-Process($FilePath, $ArgumentList, $WindowStyle, [switch]$PassThru, $RedirectStandardOutput, $RedirectStandardError) {
    $line = $ArgumentList -join ' '
    $code = 0
    if ($line -match 'stop-server\.ps1') {
      $run.stops++
      Check-Restored
      Check ($line -match '-ProcessId 12345 -WaitS 180') "$case stops the launched PID"
      if ($case -eq 'stopThrow') { throw 'cannot start stop helper' }
      if ($case -eq 'badStop') { $code = 3 }
    } else {
      $run.starts++
      $key = $env:RADIANCE_API_KEY
      Check ($key -cmatch '^sk-[0-9A-F]{64}$' -and $run.tokens -cnotcontains $key) "$case fresh key per launch"
      $run.tokens += $key
      Check ($line.Contains('-Listen 127.0.0.1 -Port 8123') -and $line.Contains('-ApiKey env:RADIANCE_API_KEY')) "$case explicit loopback and key reference"
      Check ($env:BRILLIANCE_NO_UPDATE_CHECK -eq '1' -and $null -eq $env:HIP_VISIBLE_DEVICES) "$case scoped launch overrides"
      if ($case -eq 'startThrow') { throw "launch failed $key" }
    }
    foreach ($secret in $run.tokens) { Check (!$line.Contains($secret)) "$case key absent from argv" }
    $proc = [pscustomobject]@{ Handle = 1; ExitCode = $code }
    Add-Member -InputObject $proc -MemberType ScriptMethod -Name WaitForExit -Value { if ($args.Count) { return $true } }
    return $proc
  }
  function Check-Request($uri, $headers, $redirects) {
    Check-Restored
    Check ($uri.StartsWith('http://127.0.0.1:8123/') -and $redirects -eq 0) "$case requests stay on loopback"
    Check ($headers.Authorization -ceq "Bearer $($run.tokens[-1])") "$case request uses the current key"
    $run.requests += ([uri]$uri).AbsolutePath
  }
  function Invoke-WebRequest($Uri, $Headers, $MaximumRedirection, [switch]$UseBasicParsing) {
    Check-Request $Uri $Headers $MaximumRedirection
    return @{ StatusCode = 200 }
  }
  function Invoke-RestMethod($Uri, $Headers, $MaximumRedirection, $Method) {
    Check-Request $Uri $Headers $MaximumRedirection
    if ($Method -eq 'Post') {
      if ($case -eq 'chatThrow') { throw $Headers.Authorization }
      return @{ choices = @(@{ message = @{ content = 'Paris' } }); usage = @{ completion_tokens = 1 } }
    }
    return @{ data = @(@{ id = 'model' }) }
  }
  $saved = @{}
  try {
    foreach ($name in 'RADIANCE_API_KEY','BRILLIANCE_NO_UPDATE_CHECK','HIP_VISIBLE_DEVICES') {
      $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
    }
    $env:RADIANCE_API_KEY = 'caller'
    $env:BRILLIANCE_NO_UPDATE_CHECK = '0'
    $env:HIP_VISIBLE_DEVICES = '9'
    foreach ($case in 'both','qwenOnly','startThrow','chatThrow','stopThrow','badStop','alive','badLog') {
      $Model = if ($case -eq 'qwenOnly') { '' } else { 'first.rad' }
      $run = @{ starts = 0; stops = 0; tokens = @(); requests = @() }
      $script:Results = New-Object System.Collections.Generic.List[object]
      $script:Excerpts = New-Object System.Collections.Generic.List[object]
      $script:Scrub = New-Object System.Collections.Generic.List[object]
      $script:Facts = @{}
      $lines = @(Invoke-ModelChecks 6>&1)
      foreach ($line in $lines) { if ("$line" -like '  FAIL *') { Write-Host "$line" } }
      $printed = $lines -join "`n"
      Check-Restored
      foreach ($secret in $run.tokens) {
        Check (!$printed.Contains($secret) -and (Protect-Text $secret) -ceq '<key>') "$case no key in output or report"
      }
      $summary = ($script:Results | ForEach-Object { $_.Verdict }) -join ','
      if ($case -in 'both','chatThrow') {
        Check ($run.starts -eq 2 -and $run.stops -eq 2) "$case both servers stopped"
        $chat = if ($case -eq 'both') { 'pass' } else { 'fail' }
        Check ($summary -eq "pass,$chat,pass,pass,$chat,pass") "$case results $summary"
      } elseif ($case -eq 'qwenOnly') {
        Check ($run.starts -eq 1 -and $summary -eq 'skip,skip,skip,pass,pass,pass') 'Qwen can run alone'
      } elseif ($case -eq 'startThrow') {
        Check ($run.starts -eq 1 -and !$run.stops -and $summary -eq 'fail,skip,skip,skip,skip,skip') 'unconfirmed launch blocks next model'
      } else {
        Check ($run.starts -eq 1 -and $run.stops -eq 1 -and $summary -eq 'pass,pass,fail,skip,skip,skip') "$case blocks next model and preserves results"
        if ($case -ne 'stopThrow') { Check ($script:Excerpts.Count -gt 0) "$case retained log excerpts" }
      }
      $expected = @('/health','/v1/models','/v1/chat/completions') * $run.stops
      Check (($run.requests -join ',') -eq ($expected -join ',')) "$case authenticated request sequence"
    }
  } finally {
    foreach ($name in $saved.Keys) { Set-BrlProcessEnv $name $saved[$name] }
  }
}

# Full takes precedence. A tools workspace has only scoped, two-target metadata.
Import-Functions $validate @('Read-ValidationMetadata')
& {
  $root = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString('N'))
  $dir = New-Item -ItemType Directory -Path (Join-Path $root 'components') -Force
  $receipt = Join-Path $dir.FullName 'validation.json'
  $manifest = Join-Path $root 'MANIFEST.json'
  try {
    $data = @{
      schema = 'brilliance.validation.v1'; package = 'Brilliance-2026.12.27-1234567-win64-full'
      brilliance = '2026.12.27'; source_commit = ('12345678' * 5); hip_runtime = $null
      toolchain = @{gpu_targets = @('gfx1200','gfx1201')}
    }
    [IO.File]::WriteAllText($receipt, ($data | ConvertTo-Json))
    Check ((Read-ValidationMetadata $root).package -eq $data.package) 'tools workspace identity'
    $data.toolchain.gpu_targets = @('gfx1201')
    [IO.File]::WriteAllText($receipt, ($data | ConvertTo-Json))
    $rejected = $false
    try { $null = Read-ValidationMetadata $root } catch { $rejected = $true }
    Check $rejected 'partial workspace targets accepted'
    [IO.File]::WriteAllText($manifest, '{"package":"original"}')
    Check ((Read-ValidationMetadata $root).package -eq 'original') 'prefer original installation manifest'
  } finally {
    [IO.File]::Delete($receipt)
    [IO.File]::Delete($manifest)
    [IO.Directory]::Delete($dir.FullName)
    [IO.Directory]::Delete($root)
  }
}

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
