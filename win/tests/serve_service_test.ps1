#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: win\serve.ps1 -Install / -Uninstall without an elevated shell -- what -WhatIf prints,
  and what the service options refuse (win\SERVICE.md). Nothing is installed, no card is used.
.DESCRIPTION
  ctest runs it (win\tests\CMakeLists.txt) with the radiance.exe of the build tree:
    powershell -File win\tests\serve_service_test.ps1 -Exe build-win\host\bin\radiance.exe
  Exit 0 when every check holds, 1 otherwise (each failure printed).
#>
param([Parameter(Mandatory)][string]$Exe)
$ErrorActionPreference = 'Stop'
$serve = Join-Path $PSScriptRoot '..\serve.ps1'
$Exe = (Resolve-Path -LiteralPath $Exe).Path
$script:failed = 0
$script:checks = 0
function Check([bool]$ok, [string]$what) {
  $script:checks++
  if (-not $ok) { $script:failed++; Write-Host "  FAIL $what" }
}
# The caller's HIP device masks are not this test's: a gate shell's HIP_VISIBLE_DEVICES=-1 ("GPUs
# hidden") would leave serve.ps1 no card and meet the refusal that keeps a start without -Cpu off the
# CPU. BRILLIANCE_SERVE_TEST_DEVICES (CMakeLists.txt) is the device table; a case that wants a mask
# sets it in its own Serve call. Process scope: the caller's shell keeps its own.
foreach ($k in 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'GPU_DEVICE_ORDINAL') {
  [Environment]::SetEnvironmentVariable($k, $null, 'Process')
}
# serve.ps1 in a PowerShell of its own, as a person runs it; its output and exit code.
function Serve([string[]]$a, [hashtable]$envSet = @{}, [string]$script = $serve) {
  $saved = @{}
  foreach ($k in $envSet.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $envSet[$k]) }
  try {
    $ErrorActionPreference = 'Continue'
    $o = & powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $script @a 2>&1 | ForEach-Object { "$_" }
    return [pscustomobject]@{ Out = ($o -join "`n"); Rc = $LASTEXITCODE }
  } finally {
    foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
  }
}
function Has([string]$text, [string]$part) { return $text.Contains($part) }
# The entries of the printed Set-ItemProperty ... -Environment MultiString -Value @(...) step.
function SvcEnvOf([string]$out) {
  $line = @($out -split "`n" | Where-Object { $_ -match '-Name Environment -Type MultiString' }) | Select-Object -First 1
  if (-not $line) { return @() }
  $i = $line.IndexOf('-Value @(')
  if ($i -lt 0) { return @() }
  return @([regex]::Matches($line.Substring($i + 9), "'([^']*)'") | ForEach-Object { $_.Groups[1].Value })
}
function DupEnvNames([string[]]$envList) {
  return @($envList | ForEach-Object { ($_ -split '=', 2)[0].ToUpperInvariant() } | Group-Object | Where-Object { $_.Count -gt 1 })
}

$tmp = Join-Path ([IO.Path]::GetTempPath()) ("brl-serve-service-test-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory $tmp | Out-Null
try {
  $profile = Join-Path $tmp 'svc test.yaml'   # a space in the path, on purpose
  [IO.File]::WriteAllText($profile, "server:`n  host: 127.0.0.1`n  port: 18364`nmodels:`n  a:`n    model: C:/nonexistent/a.rad`n")
  $name = 'Brilliance-svc-test'

  # ---- -Install -WhatIf with a key, a card, the LAN and a named service
  $key = 'sk-serve-service-test-7d3c'
  $r = Serve @($profile, '-Install', '-WhatIf', '-Exe', $Exe, '-Name', 'Brl-SvcTest', '-Device', '2',
               '-Listen', '0.0.0.0', '-Port', '18365', '-ApiKey', 'env:BRL_SVC_TEST_KEY') @{ BRL_SVC_TEST_KEY = $key; HIP_VISIBLE_DEVICES = $null; BRILLIANCE_HF_CACHE = 'X:\test-hf' }
  $o = $r.Out
  Check ($r.Rc -eq 0) "-Install -WhatIf exits 0 (got $($r.Rc)):`n$o"
  Check (Has $o 'Nothing was changed') 'says nothing was changed'
  Check (-not (Has $o $key)) 'never prints the key'
  $data = Join-Path $env:ProgramData 'Brilliance'
  $yaml = Join-Path $data 'Brl-SvcTest\Brl-SvcTest.yaml'
  $keyFile = Join-Path $data 'keys\Brl-SvcTest.key'
  $sc = Join-Path $env:SystemRoot 'System32\sc.exe'
  $icacls = Join-Path $env:SystemRoot 'System32\icacls.exe'
  # the service's command line, exactly: the exe quoted (a space in the build path is likely), the
  # key by file, delayed automatic start
  $q = if ($Exe -match '\s') { "\`"$Exe\`"" } else { $Exe }
  $bin = "$q --service Brl-SvcTest --config $yaml --env-from-file BRL_SVC_TEST_KEY=$keyFile"
  Check (Has $o "$sc create Brl-SvcTest binPath= `"$bin`" start= delayed-auto DisplayName= `"Brilliance (svc test)`"") "sc.exe create line:`n$o"
  Check (Has $o "$sc description Brl-SvcTest ") 'a description'
  # the settings sc.exe cannot make, by radiance itself (--service-config; issue #7: no Add-Type),
  # shown as the step runs it: the exe quoted once (Quote-Arg), not escaped as inside binPath=
  $qe = if ($Exe -match '\s') { "`"$Exe`"" } else { $Exe }
  Check (Has $o "$qe --service-config Brl-SvcTest --failure-actions 86400 restart/120000,none/0") "restart once after 2 minutes, then nothing:`n$o"
  Check (Has $o "$qe --service-config Brl-SvcTest --failure-actions-flag 1") 'non-crash failures count'
  Check (Has $o "$qe --service-config Brl-SvcTest --preshutdown-ms 180000") 'a 180 s preshutdown wait'
  Check (-not (Has $o 'BrlSvc') -and -not (Has $o 'Add-Type')) 'nothing is compiled into PowerShell'
  Check (Has $o "-Name Environment -Type MultiString -Value @('HIP_VISIBLE_DEVICES=2', 'BRILLIANCE_HF_CACHE=X:\test-hf', 'BRILLIANCE_SERVER_HOST=0.0.0.0', 'BRILLIANCE_SERVER_PORT=18365', 'BRILLIANCE_SERVER_API_KEY=env:BRL_SVC_TEST_KEY')") "the card, the model store and the listener in the service environment:`n$o"
  Check (Has $o "$icacls $(Split-Path $keyFile) /inheritance:r /grant:r *S-1-5-18:(OI)(CI)F *S-1-5-32-544:(OI)(CI)F`n") 'the key folder: SYSTEM and Administrators only'
  Check (Has $o "$icacls $data /inheritance:r /grant:r *S-1-5-18:(OI)(CI)F *S-1-5-32-544:(OI)(CI)F *S-1-5-32-545:(OI)(CI)RX") 'the data folder: users read'
  Check (Has $o "[IO.File]::WriteAllText('$keyFile', `$env:BRL_SVC_TEST_KEY <not shown>)") 'the key written to its file, not shown'
  # the service's YAML is the profile as it is; -Listen, -Port and -ApiKey are in its environment
  foreach ($l in '| server:', '|   host: 127.0.0.1', '|   port: 18364', '|     model: C:/nonexistent/a.rad') {
    Check (Has $o $l) "the service's YAML has '$l':`n$o"
  }
  Check (Has $o 'the service will listen on 0.0.0.0 port 18365 (host from environment (BRILLIANCE_SERVER_HOST), port from environment (BRILLIANCE_SERVER_PORT)), API key from BRL_SVC_TEST_KEY') "radiance's reader says what the service will listen on:`n$o"
  Check (Has $o "--config $yaml --check") 'the YAML checked by radiance'
  # the steps come in the order they must run
  $order = @("WriteAllText('$yaml'", "WriteAllText('$keyFile'", '--check', 'Assert-ServiceCode ', "$sc create", '--failure-actions ', 'Set-ItemProperty', "$sc qfailure")
  $at = -1; $inOrder = $true
  foreach ($x in $order) { $i = $o.IndexOf($x); if ($i -le $at) { $inOrder = $false }; $at = $i }
  Check $inOrder 'the steps are in order'

  # ---- the program's permissions: a copy in this user's temp folder is one a real -Install refuses
  $loose = Join-Path $tmp 'loose\bin\radiance.exe'
  New-Item -ItemType Directory (Split-Path $loose) | Out-Null
  [IO.File]::WriteAllText($loose, 'never run')
  # serve.ps1's own functions, without running it.
  $ast = [Management.Automation.Language.Parser]::ParseFile((Resolve-Path $serve).Path, [ref]$null, [ref]$null)
  $names = 'Get-Attributes', 'Get-PathSecurity', 'Get-PathEntries', 'Get-SidName', 'Get-SecurityIssue', 'Add-PathIssue', 'Resolve-ServicePath',
           'Get-ServicePathIssues', 'Get-ServiceCode', 'Format-ServiceIssues', 'Assert-ServiceCode', 'Get-InstalledServiceIssues',
           'Add-Native', 'Add-Ps', 'Invoke-Steps', 'Quote-Arg'
  $defs = @($ast.FindAll({ param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -in $names }, $false))
  Check ($defs.Count -eq $names.Count) "serve.ps1 has the $($names.Count) functions under test (found $($defs.Count))"
  . ([scriptblock]::Create((($defs | ForEach-Object { $_.Extent.Text }) -join "`n")))
  # The real reader, on real files: nothing is written.
  $code = Get-ServiceCode $loose @()
  $found = @(Get-ServicePathIssues $code.Trees $code.Folders)
  Check ($found.Count -gt 0) "a program in the user's temp folder is unsafe"
  Check (-not (Get-SecurityIssue (Get-PathSecurity $sc) $true)) 'Windows'' own sc.exe is safe'
  Check (-not (Get-SecurityIssue (Get-PathSecurity $env:ProgramFiles) $true)) 'Program Files is safe'

  # The rest with a made-up disk in place of the reader: no ACL is read or changed.
  $SYS = 'S-1-5-18'; $ADM = 'S-1-5-32-544'; $USR = 'S-1-5-32-545'; $AUTH = 'S-1-5-11'; $ME = 'S-1-5-21-1-2-3-1001'
  $TI = 'S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464'
  function Ace([string]$sid, [int]$rights, [switch]$InheritOnly, [switch]$Deny) {
    return [pscustomobject]@{ Sid = $sid; Allow = -not $Deny; Rights = $rights; InheritOnly = [bool]$InheritOnly }
  }
  $FULL = 0x1F01FF; $RX = 0x1200A9; $MODIFY = 0x1301BF
  function Node([object[]]$extra = @(), [string]$owner = $ADM, [switch]$File, [string]$Link = '', [switch]$IsLink) {
    return [pscustomobject]@{ IsDir = -not $File; IsLink = ([bool]$Link -or [bool]$IsLink); Target = $Link; Owner = $owner
                              Rules = @((Ace $SYS $FULL), (Ace $ADM $FULL), (Ace $USR $RX)) + $extra }
  }
  # An administrator's install as Windows makes one: C:\ lets any user add folders, and Program Files
  # carries inherit-only entries.
  function New-Disk {
    $d = @{}
    $d['C:\'] = Node @((Ace $AUTH 4), (Ace $AUTH 0x10000 -InheritOnly)) -owner $TI
    $d['C:\PF'] = Node @((Ace 'S-1-3-0' 0x10000000 -InheritOnly)) -owner $TI
    $d['C:\PF\B'] = Node
    $d['C:\PF\B\bin'] = Node
    $d['C:\PF\B\bin\radiance.exe'] = Node -File
    $d['C:\PF\B\bin\engine.dll'] = Node -File
    $d['C:\PF\B\share'] = Node
    $d['C:\PF\B\share\radiance'] = Node
    $d['C:\PF\B\share\radiance\k.dll'] = Node -File
    return $d
  }
  function Get-PathSecurity([string]$path) {
    $n = $disk[$path]
    if ($null -eq $n) { throw 'it is not there' }
    if ($n -is [string]) { throw $n }
    return $n
  }
  function Get-PathEntries([string]$dir) { return @($disk.Keys | Where-Object { $_ -ne $dir -and [IO.Path]::GetDirectoryName($_) -eq $dir }) }
  $trees = 'C:\PF\B\bin', 'C:\PF\B\share'; $folders = 'C:\PF\B'
  function Issues { return @(Get-ServicePathIssues $trees $folders) }

  $disk = New-Disk
  Check ((Issues).Count -eq 0) "an administrator's install passes: $(Issues)"
  $disk['C:\PF\B\bin'] = Node @((Ace $USR 2 -Deny), (Ace 'S-1-3-0' $FULL), (Ace 'S-1-3-4' $FULL))
  Check ((Issues).Count -eq 0) "a Deny, CREATOR OWNER and OWNER RIGHTS are no one else's access: $(Issues)"
  foreach ($case in @(
      @('the program', 'C:\PF\B\bin\radiance.exe', (Node @((Ace $USR $MODIFY)) -File)),
      @('a DLL beside it', 'C:\PF\B\bin\engine.dll', (Node @((Ace $ME 2)) -File)),
      @('a plugin', 'C:\PF\B\share\radiance\k.dll', (Node @((Ace $AUTH 0x40000)) -File)),
      @('a folder files can be added to', 'C:\PF\B\bin', (Node @((Ace $USR 2)))),
      @('the package folder', 'C:\PF\B', (Node @((Ace $USR 4)))),
      @('generic write', 'C:\PF\B\bin', (Node @((Ace $USR 0x40000000)))),
      @('generic all', 'C:\PF\B\bin', (Node @((Ace $USR 0x10000000)))),
      @('another owner', 'C:\PF\B\bin\engine.dll', (Node -File -owner $ME)),
      @('a folder above that can be renamed', 'C:\PF', (Node @((Ace $AUTH 0x10000)))),
      @('a folder above whose children can be deleted', 'C:\PF', (Node @((Ace $AUTH 0x40)))),
      @('another owner above', 'C:\PF', (Node -owner $ME)),
      @('permissions that cannot be read', 'C:\PF\B\bin\engine.dll', 'Access is denied'),
      @('a link inside', 'C:\PF\B\share\radiance\k.dll', (Node -File -Link 'C:\PF\B\bin\engine.dll')))) {
    $disk = New-Disk
    $disk[$case[1]] = $case[2]
    $i = Issues
    Check ($i.Count -gt 0 -and (($i -join "`n").Contains($case[1]))) "unsafe: $($case[0]) is named: $($i -join '; ')"
  }
  $disk = New-Disk
  $i = @(Get-ServicePathIssues @('\\server\share\bin') @())
  Check ($i.Count -eq 1 -and (Has $i[0] 'local drive')) "a network path is refused: $i"
  $i = @(Get-ServicePathIssues @('C:\PF\B\missing') @())
  Check ($i.Count -eq 1 -and (Has $i[0] 'cannot be checked')) "a missing folder is refused: $i"
  $i = @(Get-ServicePathIssues @('C:\') @())
  Check ($i.Count -gt 0) 'a whole drive is refused'

  # An install -Update manages: R\current is a junction, checked itself and then where it leads.
  function New-Managed([object]$link, [object]$real = (Node)) {
    $d = New-Disk
    $d['C:\PF\R'] = Node; $d['C:\PF\R\current'] = $link; $d['C:\PF\R\versions'] = Node; $d['C:\PF\R\versions\1'] = $real
    $d['C:\PF\R\versions\1\bin'] = Node; $d['C:\PF\R\versions\1\bin\radiance.exe'] = Node -File
    return $d
  }
  $trees = @('C:\PF\R\current\bin'); $folders = @('C:\PF\R\current')
  $disk = New-Managed (Node -Link 'C:\PF\R\versions\1')
  Check ((Issues).Count -eq 0) "through a safe junction: $(Issues)"
  $disk = New-Managed (Node -Link 'versions\1')
  Check ((Issues).Count -eq 0) "through a safe relative link: $(Issues)"
  $disk = New-Managed (Node @((Ace $USR 0x100)) -Link 'C:\PF\R\versions\1')
  Check ((Has "$(Issues)" 'C:\PF\R\current can be changed')) "a junction a user can turn elsewhere: $(Issues)"
  $disk = New-Managed (Node -Link 'C:\PF\R\versions\1') (Node @((Ace $USR $MODIFY)))
  Check ((Has "$(Issues)" 'C:\PF\R\versions\1 can be changed')) "an unsafe target behind a safe junction: $(Issues)"
  $disk = New-Managed (Node -IsLink)
  Check ((Has "$(Issues)" 'target cannot be read')) "a link that cannot be followed: $(Issues)"
  $disk = New-Managed (Node -Link 'C:\PF\R\current')
  Check ((Has "$(Issues)" 'too many links')) "a link to itself ends: $(Issues)"
  $disk = New-Managed (Node -Link '\\?\Volume{0}\x')
  Check ((Has "$(Issues)" 'local drive')) "a link off the lettered drives: $(Issues)"

  # On a refusal no step after the check runs: sc.exe is never called.
  $trees = 'C:\PF\B\bin', 'C:\PF\B\share'; $folders = 'C:\PF\B'
  $ran = New-Object System.Collections.Generic.List[string]
  function Invoke-Native([string]$exe, [string]$argLine, [int[]]$ok) { $ran.Add("$exe $argLine") }
  foreach ($safe in $true, $false) {
    $disk = New-Disk
    if (-not $safe) { $disk['C:\PF\B\bin'] = Node @((Ace $USR $MODIFY)) }
    $ran.Clear(); $said = ''
    $steps = New-Object System.Collections.Generic.List[object]
    Add-Ps 'Assert-ServiceCode' { param($d) Assert-ServiceCode $d.Code } @{ Code = [pscustomobject]@{ Trees = $trees; Folders = $folders } }
    Add-Native 'sc.exe' 'create Brl-SvcTest'
    try { Invoke-Steps 6>$null } catch { $said = "$($_.Exception.Message)" }
    if ($safe) { Check ($ran.Count -eq 1 -and -not $said) "a safe program reaches sc create: $said" }
    else { Check ($ran.Count -eq 0 -and (Has $said 'refusing to register the service') -and (Has $said 'does not change them')) "an unsafe one never does: $said" }
  }

  # A service that is registered already, by what the SCM has for it (a made-up registry value).
  $image = '"C:\PF\B\bin\radiance.exe" --service X --config C:\PD\X\X.yaml'; $svcEnvironment = @('RADIANCE_HOME=C:\PF\B\share\radiance;C:\Loose')
  function Get-ItemProperty([string]$LiteralPath) { return [pscustomobject]@{ ImagePath = $image; Environment = $svcEnvironment } }
  $disk = New-Disk; $disk['C:\PD'] = Node; $disk['C:\PD\X'] = Node; $disk['C:\Loose'] = Node -owner $ME
  $i = @(Get-InstalledServiceIssues 'HKLM:\made-up' 'C:\PD\X')
  Check ($i.Count -eq 1 -and (Has $i[0] 'C:\Loose is owned by')) "an installed service's plugin home is checked: $($i -join '; ')"
  $image = 'C:\PF\B\bin\radiance.exe --service X'; $svcEnvironment = $null
  Check (@(Get-InstalledServiceIssues 'HKLM:\made-up' 'C:\PD\X').Count -eq 0) 'an unquoted program path is read'
  $disk['C:\PD\X'] = Node @((Ace $USR 2))
  Check ((Has "$(Get-InstalledServiceIssues 'HKLM:\made-up' 'C:\PD\X')" 'C:\PD\X can be changed')) 'its configuration folder is checked'
  $image = ''
  Check ((Has "$(Get-InstalledServiceIssues 'HKLM:\made-up' 'C:\PD\X')" 'cannot be read')) 'a service with no program path is reported'
  Remove-Item Function:\Get-ItemProperty

  # -WhatIf says so and still prints the steps.
  $r = Serve @($profile, '-Install', '-WhatIf', '-Exe', $Exe, '-Device', '2')
  $here = Get-ServiceCode $Exe @()
  . ([scriptblock]::Create((($defs | Where-Object { $_.Name -in 'Get-PathSecurity', 'Get-PathEntries' } | ForEach-Object { $_.Extent.Text }) -join "`n")))
  $loosely = @(Get-ServicePathIssues $here.Trees $here.Folders).Count -gt 0
  Check ($r.Rc -eq 0 -and (Has $r.Out '-Install would refuse this') -eq $loosely -and (Has $r.Out 'Nothing was changed')) "-WhatIf reports the program folder's permissions:`n$($r.Out)"

  # ---- defaults: the profile's name, no key, manual start, no restart, a longer stop timeout
  # (one card and no integrated GPU: no mask to set)
  $r = Serve @($profile, '-Install', '-WhatIf', '-Exe', $Exe, '-Manual', '-NoRestart', '-StopTimeoutS', '600') @{ HIP_VISIBLE_DEVICES = $null; BRILLIANCE_HF_CACHE = $null; BRILLIANCE_SERVE_TEST_DEVICES = '0:3:0' }
  $o = $r.Out
  Check ($r.Rc -eq 0) "defaults: exit 0 (got $($r.Rc)):`n$o"
  # the profile's name made a service name: 'svc test' -> Brilliance-svc-test; the display name keeps it
  Check (Has $o "$sc create $name binPath= ") "the default name ${name}:`n$o"
  Check (Has $o "--service $name --config $(Join-Path $data "$name\$name.yaml")") 'the service, its YAML in its own folder'
  Check (Has $o 'DisplayName= "Brilliance (svc test)"') 'the display name keeps the profile''s'
  Check (Has $o "start= demand") '-Manual: on demand'
  Check (Has $o "--stop-timeout 600") '-StopTimeoutS reaches the command line'
  Check (Has $o "--service-config $name --preshutdown-ms 600000") 'the preshutdown wait covers the stop timeout'
  Check (Has $o "--service-config $name --failure-actions 86400 none/0") '-NoRestart: no action'
  Check (-not (Has $o 'keys')) 'no key, no key folder'
  Check (-not (Has $o 'MultiString')) 'no environment to set'

  # The routing file stays in profiles when the service YAML moves to ProgramData.
  $experimental = New-Item -ItemType Directory -Path (Join-Path $tmp 'experimental')
  $heat = Join-Path $tmp 'ds41-1214-live-expert-profile-43l.json'
  $heatYaml = Join-Path $experimental.FullName 'heat.yaml'
  $setting = '    expert-profile: ../ds41-1214-live-expert-profile-43l.json'
  [IO.File]::WriteAllText($heatYaml, [IO.File]::ReadAllText($profile) + $setting + [Environment]::NewLine)
  $heatArgs = @($heatYaml, '-Install', '-WhatIf', '-Exe', $Exe, '-Device', '2')
  $r = Serve $heatArgs
  Check ($r.Rc -ne 0 -and (Has $r.Out 'Missing expert-profile')) "missing routing file refused: $($r.Out)"
  [IO.File]::WriteAllText($heat, '{}')
  $r = Serve $heatArgs
  $absolute = '    expert-profile: "' + $heat.Replace('\', '/') + '"'
  Check ($r.Rc -eq 0 -and (Has $r.Out $absolute)) "service copy keeps the routing file: $($r.Out)"
  $r = Serve ($heatArgs + @('-Ppc'))
  Check ($r.Rc -eq 0 -and (Has $r.Out $absolute) -and (Has $r.Out "'BRILLIANCE_PPC=1'")) "a service serves it with one process a card: $($r.Out)"

  # A service runs with a copy of the profile away from its relative expert recording.
  foreach ($leaf in 'ernie55-expert-profile.json', 'glm53-expert-profile.json', 'hy4-expert-profile.json') {
    $file = Join-Path $experimental.FullName $leaf
    [IO.File]::WriteAllText($file, '{}')
    $bare = Join-Path $experimental.FullName 'bare.yaml'
    [IO.File]::WriteAllText($bare, [IO.File]::ReadAllText($profile) + "    expert-profile: $leaf" + [Environment]::NewLine)
    $r = Serve @($bare, '-Install', '-WhatIf', '-Exe', $Exe, '-Device', '2')
    $absolute = '    expert-profile: "' + $file.Replace('\', '/') + '"'
    Check ($r.Rc -eq 0 -and (Has $r.Out $absolute)) "service resolves bare $leaf in the original folder"
  }
  $flash = Join-Path $tmp 'nemochonk-flash-expert-profile.json'
  [IO.File]::WriteAllText($heatYaml, [IO.File]::ReadAllText($heatYaml).Replace(
      'ds41-1214-live-expert-profile-43l.json', 'nemochonk-flash-expert-profile.json'))
  $r = Serve $heatArgs
  Check ($r.Rc -ne 0 -and (Has $r.Out 'Missing expert-profile')) "missing Flash recording refused: $($r.Out)"
  [IO.File]::WriteAllText($flash, '{}')
  $r = Serve ($heatArgs + @('-Ppc'))
  $absolute = '    expert-profile: "' + $flash.Replace('\', '/') + '"'
  Check ($r.Rc -eq 0 -and (Has $r.Out $absolute)) "Flash service keeps its expert recording: $($r.Out)"

  # The two historical 36 GiB names resolve by short name and flag the larger pool before launch.
  foreach ($variant in 'pool36', 'heat36') {
    $r = Serve @("deepseek41-4card-$variant", '-WhatIf', '-Exe', $Exe, '-Bus', '3,6,9,32')
    Check ($r.Rc -eq 0 -and (Has $r.Out 'DeepSeek TP4 42 GiB host pool. Allow 80 GiB available RAM.') -and
           (Has $r.Out 'nothing was started')) "42 GiB $variant warning and dry run: $($r.Out)"
  }

  $r = Serve @('deepseek41-4card-wave4', '-WhatIf', '-Exe', $Exe, '-Bus', '3,6,9,32')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'DeepSeek TP4 52 GiB host pool. Allow 90 GiB available RAM.') -and
         (Has $r.Out 'nothing was started')) "DSpark warning and dry run: $($r.Out)"
  foreach ($cards in 2,4) {
    $buses = if ($cards -eq 2) { '3,9' } else { '3,6,9,32' }
    $r = Serve @("deepseek41-$($cards)card-pearcenator", '-WhatIf', '-Exe', $Exe, '-Bus', $buses)
    $stack = if ($cards -eq 4) { 'pearce_r4d,libr4d,spechub,libavx,libref' } else { 'pearce_r4d,libr4d,spechub,libref' }
    Check ($r.Rc -eq 0 -and (Has $r.Out $stack) -and
           (Has $r.Out 'nothing was started')) "Pearcenator TP$cards dry run: $($r.Out)"
  }
  foreach ($old in 'deepseek41-4card', 'deepseek41-4card-heat') {
    $r = Serve @($old, '-WhatIf', '-Exe', $Exe)
    Check ($r.Rc -ne 0 -and (Has $r.Out 'deepseek41-4card-wave4')) "retired $old requires explicit choice: $($r.Out)"
  }

  # ---- refusals
  $r = Serve @($profile, '-Install', '-WhatIf', '-Exe', $Exe, '-ApiKey', 'env:BRL_SVC_TEST_UNSET') @{ BRL_SVC_TEST_UNSET = $null }
  Check ($r.Rc -ne 0 -and (Has $r.Out 'is not set in this shell')) "an unset key variable is refused:`n$($r.Out)"
  $r = Serve @($profile, '-Install', '-WhatIf', '-Exe', $Exe, '-ApiKey', 'sk-literal')
  Check ($r.Rc -ne 0 -and (Has $r.Out 'a key itself does not belong on a command line')) 'a literal key is refused'
  [IO.File]::WriteAllText((Join-Path $tmp 'withkey.yaml'), "server:`n  api-key: sk-in-the-file`nmodels:`n  a:`n    model: C:/x.rad`n")
  $r = Serve @((Join-Path $tmp 'withkey.yaml'), '-Install', '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out 'holds an API key itself')) "a profile with a key in it is refused:`n$($r.Out)"
  # ---- -WhatIf without -Install: what a start would set and run; nothing started, no file written
  $r = Serve @($profile, '-WhatIf', '-Exe', $Exe, '-Device', '2') @{ HIP_VISIBLE_DEVICES = $null }
  Check ($r.Rc -eq 0 -and (Has $r.Out 'nothing was started') -and (Has $r.Out 'HIP_VISIBLE_DEVICES=2') -and
         (Has $r.Out "--config ")) "-WhatIf alone prints the start:`n$($r.Out)"
  $r = Serve @($profile, '-WhatIf', '-Check', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out 'one at a time')) '-WhatIf with -Check is refused'

  # ---- the environment: a profile's `# brilliance-env:` lines and -Env (ENVIRONMENT in serve.ps1)
  $envProfile = Join-Path $tmp 'env test.yaml'
  [IO.File]::WriteAllText($envProfile, "# brilliance-env: GPU_FLUSH_ON_EXECUTION=1`n# brilliance-env: HIP_BRL_TEST_A=a, AMD_BRL_TEST_B=b=c`nserver:`n  host: 127.0.0.1`n  port: 18366`nmodels:`n  a:`n    model: C:/nonexistent/a.rad`n")
  # one comma-joined string, as powershell -File hands an array over
  $r = Serve @($envProfile, '-WhatIf', '-Exe', $Exe, '-Env', 'GPU_FLUSH_ON_EXECUTION=0,RADIANCE_BRL_TEST=r') @{ HIP_VISIBLE_DEVICES = $null }
  $o = $r.Out
  Check ($r.Rc -eq 0) "-Env with -WhatIf exits 0:`n$o"
  Check (Has $o 'serve: environment GPU_FLUSH_ON_EXECUTION=0 (from -Env)') "-Env overrides the profile's line:`n$o"
  Check (Has $o 'serve: environment HIP_BRL_TEST_A=a (from the profile env test.yaml)') "a profile line with two variables:`n$o"
  Check (Has $o 'serve: environment AMD_BRL_TEST_B=b=c (from the profile env test.yaml)') "a value may hold '=':`n$o"
  Check (Has $o 'serve: environment RADIANCE_BRL_TEST=r (from -Env)') "-Env adds a variable:`n$o"
  $r = Serve @($envProfile, '-Install', '-WhatIf', '-Exe', $Exe, '-Device', '2') @{ HIP_VISIBLE_DEVICES = $null; BRILLIANCE_HF_CACHE = $null }
  Check (Has $r.Out "-Name Environment -Type MultiString -Value @('HIP_VISIBLE_DEVICES=2', 'GPU_FLUSH_ON_EXECUTION=1', 'HIP_BRL_TEST_A=a', 'AMD_BRL_TEST_B=b=c')") "the profile's variables in the service environment:`n$($r.Out)"
  foreach ($bad in @(@('PATH=x', 'is not one serve.ps1 sets'), @('HIP_VISIBLE_DEVICES=1', 'choose the cards with -Bus'),
                     @('RADIANCE_API_KEY=x', 'looks like a secret'), @('GPU_X', 'is not NAME=VALUE'), @('GPU_X=', 'has no value'))) {
    $r = Serve @($profile, '-WhatIf', '-Exe', $Exe, '-Env', $bad[0])
    Check ($r.Rc -ne 0 -and (Has $r.Out $bad[1])) "-Env $($bad[0]) is refused ('$($bad[1])'):`n$($r.Out)"
  }
  $r = Serve @($profile, '-Uninstall', '-WhatIf', '-Env', 'GPU_X=1')
  Check ($r.Rc -ne 0 -and (Has $r.Out '-Env goes with a start or -Install')) '-Env with -Uninstall is refused'

  # ---- service environment: case-insensitive dedup, Set-RunEnv precedence and masked variables
  $envFnDefs = @($ast.FindAll({ param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Get-ServiceEnvList' }, $false))
  Check ($envFnDefs.Count -eq 1) 'serve.ps1 has Get-ServiceEnvList'
  . ([scriptblock]::Create($envFnDefs[0].Extent.Text))
  # -Ppc's BRILLIANCE_PPC=1 over a lower-case profile/-Env value of another spelling
  $got = @(Get-ServiceEnvList @{ brilliance_ppc = '0'; hip_visible_devices = '4' } @('brilliance_ppc','hip_visible_devices') ([ordered]@{ BRILLIANCE_PPC = '1' }) '2' '')
  Check ($got -contains 'HIP_VISIBLE_DEVICES=2') 'selected card mask overrides profile environment'
  $ppc = @($got | Where-Object { $_ -like 'BRILLIANCE_PPC=*' })
  Check ($ppc.Count -eq 1 -and ($ppc[0] -split '=', 2)[1] -eq '1' -and (DupEnvNames $got).Count -eq 0) "Get-ServiceEnvList: -Ppc wins over a mixed-case lower value, once: $($got -join ', ')"
  # $serverEnv $null masks $envSet and the shell's model store rather than emitting NAME= or falling back
  $got = @(Get-ServiceEnvList @{ BRILLIANCE_PPC = '1' } @('BRILLIANCE_PPC') ([ordered]@{ BRILLIANCE_PPC = $null; BRILLIANCE_HF_CACHE = $null }) '' 'C:\shell-cache')
  Check ($got.Count -eq 0) "Get-ServiceEnvList: masked variables are omitted: $($got -join ', ')"
  $got = @(Get-ServiceEnvList @{ BRILLIANCE_PPC = '1' } @('BRILLIANCE_PPC') ([ordered]@{ BRILLIANCE_PPC = $null }) '-1' '')
  Check ($got.Count -eq 1 -and $got[0] -eq 'HIP_VISIBLE_DEVICES=-1') "Get-ServiceEnvList: an explicit mask is kept beside masked values: $($got -join ', ')"
  # RADIANCE_HOME from activation ($serverEnv) beats -Env/profile, and the shell HF cache is the last fallback
  $got = @(Get-ServiceEnvList @{ radiance_home = 'C:\profile-home' } @('radiance_home') ([ordered]@{ RADIANCE_HOME = 'C:\active-home' }) '' '')
  $rh = @($got | Where-Object { $_ -like 'RADIANCE_HOME=*' })
  Check ($rh.Count -eq 1 -and ($rh[0] -split '=', 2)[1] -eq 'C:\active-home' -and (DupEnvNames $got).Count -eq 0) "Get-ServiceEnvList: RADIANCE_HOME precedence: $($got -join ', ')"
  $got = @(Get-ServiceEnvList @{} @() ([ordered]@{ BRILLIANCE_PPC = $null }) '' 'C:\shell-cache')
  Check ($got.Count -eq 1 -and $got[0] -eq 'BRILLIANCE_HF_CACHE=C:\shell-cache') "Get-ServiceEnvList: shell model store used when not set or masked elsewhere: $($got -join ', ')"

  # End to end through -Install -WhatIf: -Ppc and -Env brilliance_ppc=0, then -Cpu masking BRILLIANCE_PPC.
  $r = Serve @($profile, '-Install', '-WhatIf', '-Exe', $Exe, '-Device', '2', '-Env', 'brilliance_ppc=0', '-Ppc') @{ HIP_VISIBLE_DEVICES = $null; BRILLIANCE_HF_CACHE = $null }
  $seList = SvcEnvOf $r.Out
  $ppc = @($seList | Where-Object { $_ -like 'BRILLIANCE_PPC=*' })
  Check ($r.Rc -eq 0 -and $ppc.Count -eq 1 -and $ppc[0] -eq 'BRILLIANCE_PPC=1' -and (DupEnvNames $seList).Count -eq 0 -and (Has $r.Out "'HIP_VISIBLE_DEVICES=2'")) "service -Ppc over -Env brilliance_ppc=0: one BRILLIANCE_PPC=1: $($r.Out)"
  # A CPU folder of its own so Assert-BrlCpuKernels finds dummy libavx/libref and never asks HIP.
  $cpuHome = Join-Path $tmp 'cpu-home'
  New-Item -ItemType Directory (Join-Path $cpuHome 'kernels') -Force | Out-Null
  [IO.File]::WriteAllText((Join-Path $cpuHome 'kernels\libavx.dll'), 'stub')
  [IO.File]::WriteAllText((Join-Path $cpuHome 'kernels\libref.dll'), 'stub')
  $r = Serve @($profile, '-Install', '-WhatIf', '-Exe', $Exe, '-Cpu', '-Env', 'BRILLIANCE_PPC=1') @{ HIP_VISIBLE_DEVICES = $null; BRILLIANCE_HF_CACHE = $null; RADIANCE_HOME = $cpuHome }
  $seList = SvcEnvOf $r.Out
  Check ($r.Rc -eq 0 -and @($seList | Where-Object { $_ -like 'BRILLIANCE_PPC=*' }).Count -eq 0 -and (Has $r.Out "'HIP_VISIBLE_DEVICES=-1'") -and (DupEnvNames $seList).Count -eq 0) "service -Cpu masks -Env BRILLIANCE_PPC=1 as Set-RunEnv does: $($r.Out)"
  # a real start: the variables reach the process, and this shell's own value comes back after it
  $stub = Join-Path $tmp 'stub radiance.cmd'
  [IO.File]::WriteAllText($stub, "@set GPU_FLUSH_ON_EXECUTION`r`n@set HIP_BRL_TEST_A`r`n@exit /b 0`r`n")
  $o = & powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -Command "`$env:GPU_FLUSH_ON_EXECUTION = '7'; & '$serve' '$envProfile' -Exe '$stub' | Out-Host; 'rc=' + `$LASTEXITCODE; 'after=' + `$env:GPU_FLUSH_ON_EXECUTION + '/' + `$env:HIP_BRL_TEST_A" 2>&1 | ForEach-Object { "$_" }
  $o = $o -join "`n"
  Check ((Has $o 'GPU_FLUSH_ON_EXECUTION=1') -and (Has $o 'HIP_BRL_TEST_A=a') -and (Has $o 'rc=0') -and (Has $o 'after=7/')) "a start sets the variables for radiance only:`n$o"
  $r = Serve @($profile, '-Install', '-Uninstall', '-WhatIf')
  Check ($r.Rc -ne 0 -and (Has $r.Out 'one at a time')) '-Install with -Uninstall is refused'
  $r = Serve @($profile, '-Install', '-Background', '-WhatIf')
  Check ($r.Rc -ne 0 -and (Has $r.Out 'neither -Check nor -Background')) '-Install with -Background is refused'
  $r = Serve @($profile, '-Install', '-WhatIf', '-Name', 'bad/name')
  Check ($r.Rc -ne 0 -and (Has $r.Out 'a service name here is')) 'a bad service name is refused'
  $r = Serve @($profile, '-Manual')
  Check ($r.Rc -ne 0 -and (Has $r.Out 'go with -Install or -Uninstall')) '-Manual without -Install is refused'

  # ---- without elevation, a real -Install or -Uninstall stops before changing anything
  $admin = (New-Object Security.Principal.WindowsPrincipal ([Security.Principal.WindowsIdentity]::GetCurrent())).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
  if (-not $admin) {
    $r = Serve @($profile, '-Install', '-Exe', $Exe, '-Name', 'Brl-SvcTest')
    Check ($r.Rc -ne 0 -and (Has $r.Out 'needs an elevated PowerShell')) "-Install unelevated is refused:`n$($r.Out)"
    $r = Serve @($profile, '-Uninstall', '-Name', 'Brl-SvcTest')
    Check ($r.Rc -ne 0 -and (Has $r.Out 'needs an elevated PowerShell')) '-Uninstall unelevated is refused'
  }

  # ---- -Uninstall -WhatIf of a service that is not there
  $r = Serve @($profile, '-Uninstall', '-WhatIf', '-Name', 'Brl-SvcTest-not-installed')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'there is no service Brl-SvcTest-not-installed; -Uninstall would do nothing')) "-Uninstall -WhatIf, nothing installed:`n$($r.Out)"

  # ---- radiance --service-config reaches the SCM (a service that is not there: 1060), and refuses
  # a command line it does not take before asking it anything
  $ErrorActionPreference = 'Continue'
  $r = (& $Exe --service-config Brl-SvcTest-not-installed --preshutdown-ms 1000 2>&1 | ForEach-Object { "$_" }) -join ' '
  $rc = $LASTEXITCODE
  $ErrorActionPreference = 'Stop'
  Check ($rc -eq 1 -and (Has $r 'OpenService') -and (Has $r '(error 1060)')) "--service-config reaches the SCM (expected exit 1 and error 1060, the service does not exist; got $rc '$r')"
  foreach ($bad in @(@('Brl-SvcTest-not-installed'), @('Brl-SvcTest-not-installed', '--failure-actions', '86400'),
                     @('Brl-SvcTest-not-installed', '--failure-actions', '86400', 'reboot/1000'),
                     @('Brl-SvcTest-not-installed', '--failure-actions-flag', 'yes'), @('Brl-SvcTest-not-installed', '--preshutdown-ms', '0'),
                     @('Brl-SvcTest-not-installed', '--start-type', 'auto'), @('a/b', '--preshutdown-ms', '1000'))) {
    $ErrorActionPreference = 'Continue'
    $r = (& $Exe --service-config @bad 2>&1 | ForEach-Object { "$_" }) -join ' '
    $rc = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    Check ($rc -eq 2 -and (Has $r 'radiance --service-config:') -and -not (Has $r 'error 1060')) "--service-config $($bad -join ' '): refused before the SCM (exit $rc '$r')"
  }
} finally {
  Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
Write-Host "serve_service_test: $($script:checks - $script:failed) of $($script:checks) checks hold"
if ($script:failed) { exit 1 }
exit 0
