#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: manage.py serve -Install / -Uninstall without an elevated shell -- what -WhatIf prints,
  and what the service options refuse (win\SERVICE.md). Nothing is installed, no card is used.
.DESCRIPTION
  ctest runs it (win\tests\CMakeLists.txt) with the radiance.exe of the build tree:
    powershell -File win\tests\serve_service_test.ps1 -Exe build-win\host\bin\radiance.exe
  Exit 0 when every check holds, 1 otherwise (each failure printed).
#>
param([Parameter(Mandatory)][string]$Exe)
$ErrorActionPreference = 'Stop'
$serve = Join-Path $PSScriptRoot '..\serve.ps1'
. (Join-Path $PSScriptRoot 'serve_fixture.ps1')
$python = Get-ServePython
$manager = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\engine\manage.py')).Path
$Exe = (Resolve-Path -LiteralPath $Exe).Path
$script:failed = 0
$script:checks = 0
function Check([bool]$ok, [string]$what) {
  $script:checks++
  if (-not $ok) { $script:failed++; Write-Host "  FAIL $what" }
}
# The caller's HIP device masks are not this test's: a gate shell's HIP_VISIBLE_DEVICES=-1 ("GPUs
# hidden") would leave the launcher no card and meet the refusal that keeps a start without -Cpu off the
# CPU. BRILLIANCE_SERVE_TEST_DEVICES (CMakeLists.txt) is the device table; a case that wants a mask
# sets it in its own Serve call. Process scope: the caller's shell keeps its own.
foreach ($k in 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'GPU_DEVICE_ORDINAL') {
  [Environment]::SetEnvironmentVariable($k, $null, 'Process')
}
# Run the isolated manager and capture its output and exit code.
function Serve([string[]]$a, [hashtable]$envSet = @{}) {
  $saved = @{}
  foreach ($k in $envSet.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $envSet[$k]) }
  try {
    $ErrorActionPreference = 'Continue'
    $o = & $python -I -B $manager serve @a 2>&1 | ForEach-Object { "$_" }
    return [pscustomobject]@{ Out = ($o -join "`n"); Rc = $LASTEXITCODE }
  } finally {
    foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
  }
}
function Has([string]$text, [string]$part) { return $text.Contains($part) }
# Read the environment from the descriptive registry step, never execute the preview.
function SvcEnvOf([string]$out) {
  foreach ($line in ($out -split "`n")) {
    if ($line -match 'Set registry Environment \(REG_MULTI_SZ\) for [^:]+: (.+)$') { return @($Matches[1] -split ', ') }
  }
  return @()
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
  Check ((Has $o "serve.cmd' '$profile' -Uninstall -Name 'Brl-SvcTest'") -and -not (Has $o 'serve.ps1')) "removal uses the quoted checkout launcher:`n$o"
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
  Check (Has $o "Set registry Environment (REG_MULTI_SZ) for Brl-SvcTest: HIP_VISIBLE_DEVICES=2, BRILLIANCE_HF_CACHE=X:\test-hf, BRILLIANCE_SERVER_HOST=0.0.0.0, BRILLIANCE_SERVER_PORT=18365, BRILLIANCE_SERVER_API_KEY=env:BRL_SVC_TEST_KEY") "the card, the model store and the listener in the service environment:`n$o"
  Check (Has $o "$icacls $(Split-Path $keyFile) /inheritance:r /grant:r *S-1-5-18:(OI)(CI)F *S-1-5-32-544:(OI)(CI)F`n") 'the key folder: SYSTEM and Administrators only'
  Check (Has $o "$icacls $data /inheritance:r /grant:r *S-1-5-18:(OI)(CI)F *S-1-5-32-544:(OI)(CI)F *S-1-5-32-545:(OI)(CI)RX") 'the data folder: users read'
  Check (Has $o "Write key from BRL_SVC_TEST_KEY (value hidden) to $keyFile") 'the key written to its file, not shown'
  # the service's YAML is the profile as it is; -Listen, -Port and -ApiKey are in its environment
  foreach ($l in '| server:', '|   host: 127.0.0.1', '|   port: 18364', '|     model: C:/nonexistent/a.rad') {
    Check (Has $o $l) "the service's YAML has '$l':`n$o"
  }
  Check (Has $o 'the service will listen on 0.0.0.0 port 18365 (host from environment (BRILLIANCE_SERVER_HOST), port from environment (BRILLIANCE_SERVER_PORT)), API key from BRL_SVC_TEST_KEY') "radiance's reader says what the service will listen on:`n$o"
  Check (Has $o "--config $yaml --check") 'the YAML checked by radiance'
  # the steps come in the order they must run
  $order = @("Write profile to $yaml", "Write key from BRL_SVC_TEST_KEY (value hidden) to $keyFile", '--check', 'Check service code permissions ', "$sc create", '--failure-actions ', 'Set registry Environment', "$sc qfailure")
  $at = -1; $inOrder = $true
  foreach ($x in $order) { $i = $o.IndexOf($x); if ($i -le $at) { $inOrder = $false }; $at = $i }
  Check $inOrder 'the steps are in order'

  # The direct ACL reader, synthetic disk and registration tests live in serve_service_test.py.
  # Compare the dry-run warning with the actual reader on this build's program folder.
  $reader = Join-Path $tmp 'permissions.py'
  [IO.File]::WriteAllText($reader, @'
import ctypes
from pathlib import Path
import sys
from unittest.mock import patch
sys.path.insert(0, str(Path(sys.argv[1]).parents[1]))
from engine import service

# A denied write must never become a grant. Substitute an in-memory
# ACCESS_DENIED_ACE for each entry while the reader examines a real file.
deny = ctypes.create_string_buffer(bytes.fromhex("01 00 18 00 02 00 00 00 01 02 00 00 00 00 00 05 20 00 00 00 21 02 00 00"))


def denied(acl, index, result):
    ctypes.cast(result, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.addressof(deny)
    return True


with patch.object(service.adv, "GetAce", side_effect=denied) as read:
    permissions = service._security(Path(sys.argv[3]))
    if not read.called or permissions.grants:
        raise AssertionError("a deny ACE is not a grant")
print(int(bool(service._code_issues(Path(sys.argv[2]), [], []))))
'@)
  $issues = & $python -I -B $reader $manager $Exe $sc
  Check ($LASTEXITCODE -eq 0 -and $issues -in '0', '1') "read the program folder's permissions: $issues"
  $r = Serve @($profile, '-Install', '-WhatIf', '-Exe', $Exe, '-Device', '2')
  Check ($r.Rc -eq 0 -and (Has $r.Out '-Install would refuse this') -eq ($issues -eq '1') -and (Has $r.Out 'Nothing was changed')) "-WhatIf reports the program folder's permissions: $($r.Out)"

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
  Check (-not (Has $o 'REG_MULTI_SZ')) 'no environment to set'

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
  Check ($r.Rc -eq 0 -and (Has $r.Out $absolute) -and (@(SvcEnvOf $r.Out) -contains 'BRILLIANCE_PPC=1')) "a service serves it with one process a card: $($r.Out)"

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

  # ---- the environment: a profile's brilliance-env lines and -Env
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
  Check (Has $r.Out "HIP_VISIBLE_DEVICES=2, GPU_FLUSH_ON_EXECUTION=1, HIP_BRL_TEST_A=a, AMD_BRL_TEST_B=b=c") "the profile's variables in the service environment:`n$($r.Out)"
  foreach ($bad in @(@('PATH=x', 'is not a supported launcher variable'), @('HIP_VISIBLE_DEVICES=1', 'choose the cards with -Bus'),
                     @('RADIANCE_API_KEY=x', 'looks like a secret'), @('GPU_X', 'is not NAME=VALUE'), @('GPU_X=', 'has no value'))) {
    $r = Serve @($profile, '-WhatIf', '-Exe', $Exe, '-Env', $bad[0])
    Check ($r.Rc -ne 0 -and (Has $r.Out $bad[1])) "-Env $($bad[0]) is refused ('$($bad[1])'):`n$($r.Out)"
  }
  $r = Serve @($profile, '-Uninstall', '-WhatIf', '-Env', 'GPU_X=1')
  Check ($r.Rc -ne 0 -and (Has $r.Out '-Env goes with a start or -Install')) '-Env with -Uninstall is refused'

  # ---- `# brilliance-env: BRILLIANCE_DS41_CONF=adjacent` on the tuned V2 profiles
  # The launcher resolves this exact profile marker to the verified dspark-conf.bin beside the
  # effective single model and never sends 'adjacent' to radiance or a service. Missing or bad:
  # warn, drop the setting (and mask any ambient value) so built-in confidence is used.
  $confDir = Join-Path $tmp 'conf model'
  New-Item -ItemType Directory $confDir | Out-Null
  $confModel = Join-Path $confDir 'm.rad'
  [IO.File]::WriteAllText($confModel, 'x')
  $confProfile = Join-Path $tmp 'ds41 adjacent.yaml'
  [IO.File]::WriteAllText($confProfile, "# brilliance-env: BRILLIANCE_DS41_CONF=adjacent`nserver:`n  host: 127.0.0.1`n  port: 18367`nmodels:`n  a:`n    model: $confModel`n")
  $confEnv = @{ HIP_VISIBLE_DEVICES = $null; BRILLIANCE_HF_CACHE = $null }
  $r = Serve @($confProfile, '-WhatIf', '-Exe', $Exe) $confEnv
  Check ($r.Rc -eq 0 -and (Has $r.Out 'WARNING: BRILLIANCE_DS41_CONF') -and (Has $r.Out 'no dspark-conf.bin is beside the model') -and
         (Has $r.Out 'built-in confidence is used') -and -not (Has $r.Out 'BRILLIANCE_DS41_CONF=')) "missing dspark-conf.bin: warns and drops the marker:`n$($r.Out)"
  # -Install -WhatIf also masks an ambient BRILLIANCE_DS41_CONF from the caller's shell.
  $ambient = @{ HIP_VISIBLE_DEVICES = $null; BRILLIANCE_HF_CACHE = $null; BRILLIANCE_DS41_CONF = 'shell-leftover' }
  $r = Serve @($confProfile, '-Install', '-WhatIf', '-Exe', $Exe, '-Device', '2') $ambient
  Check ($r.Rc -eq 0 -and (@(SvcEnvOf $r.Out | Where-Object { $_ -like 'BRILLIANCE_DS41_CONF=*' })).Count -eq 0) "missing file: nothing in the service environment:`n$($r.Out)"
  # A wrong-size file is rejected before hashing; a right-size wrong-hash file is rejected too.
  $confFile = Join-Path $confDir 'dspark-conf.bin'
  [IO.File]::WriteAllText($confFile, 'bad')
  $r = Serve @($confProfile, '-WhatIf', '-Exe', $Exe) $confEnv
  Check ($r.Rc -eq 0 -and (Has $r.Out 'it is 3 bytes, not 537616') -and -not (Has $r.Out 'BRILLIANCE_DS41_CONF=')) "wrong-size dspark-conf.bin: warns and drops the marker:`n$($r.Out)"
  # -Model changes the effective single model; the lookup follows it to that folder.
  $altDir = Join-Path $tmp 'alt model'
  New-Item -ItemType Directory $altDir | Out-Null
  $altModel = Join-Path $altDir 'alt.rad'
  [IO.File]::WriteAllText($altModel, 'x')
  [IO.File]::WriteAllText((Join-Path $altDir 'dspark-conf.bin'), 'alt-bad')
  $r = Serve @($confProfile, '-Model', $altModel, '-WhatIf', '-Exe', $Exe) $confEnv
  Check ($r.Rc -eq 0 -and (Has $r.Out 'it is 7 bytes, not 537616')) "the lookup follows -Model to its folder:`n$($r.Out)"
  [IO.File]::WriteAllBytes($confFile, (New-Object byte[] 537616))
  $r = Serve @($confProfile, '-WhatIf', '-Exe', $Exe) $confEnv
  Check ($r.Rc -eq 0 -and (Has $r.Out 'its SHA-256 does not match the verified head') -and -not (Has $r.Out 'BRILLIANCE_DS41_CONF=')) "wrong-hash dspark-conf.bin: warns and drops the marker:`n$($r.Out)"
  # An explicit -Env path override stands (used verbatim, no hash check); -Env adjacent is refused.
  $myConf = Join-Path $tmp 'my-conf.bin'
  [IO.File]::WriteAllText($myConf, 'own')
  $r = Serve @($confProfile, '-WhatIf', '-Exe', $Exe, '-Env', "BRILLIANCE_DS41_CONF=$myConf") $confEnv
  Check ($r.Rc -eq 0 -and (Has $r.Out "BRILLIANCE_DS41_CONF=$myConf (from -Env)") -and -not (Has $r.Out 'WARNING: BRILLIANCE_DS41_CONF')) "-Env path overrides the marker:`n$($r.Out)"
  $r = Serve @($confProfile, '-WhatIf', '-Exe', $Exe, '-Env', 'BRILLIANCE_DS41_CONF=adjacent') $confEnv
  Check ($r.Rc -ne 0 -and (Has $r.Out 'give its full path with -Env')) "-Env adjacent is refused:`n$($r.Out)"

  # Direct environment precedence and masking tests live in serve_service_test.py.
  # End to end through -Install -WhatIf: -Ppc and -Env brilliance_ppc=0, then -Cpu masking BRILLIANCE_PPC.
  $r = Serve @($profile, '-Install', '-WhatIf', '-Exe', $Exe, '-Device', '2', '-Env', 'brilliance_ppc=0', '-Ppc') @{ HIP_VISIBLE_DEVICES = $null; BRILLIANCE_HF_CACHE = $null }
  $seList = SvcEnvOf $r.Out
  $ppc = @($seList | Where-Object { $_ -like 'BRILLIANCE_PPC=*' })
  Check ($r.Rc -eq 0 -and $ppc.Count -eq 1 -and $ppc[0] -eq 'BRILLIANCE_PPC=1' -and (DupEnvNames $seList).Count -eq 0 -and ($seList -contains 'HIP_VISIBLE_DEVICES=2')) "service -Ppc over -Env brilliance_ppc=0: one BRILLIANCE_PPC=1: $($r.Out)"
  # A CPU folder of its own so Assert-BrlCpuKernels finds dummy libavx/libref and never asks HIP.
  $cpuHome = Join-Path $tmp 'cpu-home'
  New-Item -ItemType Directory (Join-Path $cpuHome 'kernels') -Force | Out-Null
  [IO.File]::WriteAllText((Join-Path $cpuHome 'kernels\libavx.dll'), 'stub')
  [IO.File]::WriteAllText((Join-Path $cpuHome 'kernels\libref.dll'), 'stub')
  $r = Serve @($profile, '-Install', '-WhatIf', '-Exe', $Exe, '-Cpu', '-Env', 'BRILLIANCE_PPC=1') @{ HIP_VISIBLE_DEVICES = $null; BRILLIANCE_HF_CACHE = $null; RADIANCE_HOME = $cpuHome }
  $seList = SvcEnvOf $r.Out
  Check ($r.Rc -eq 0 -and @($seList | Where-Object { $_ -like 'BRILLIANCE_PPC=*' }).Count -eq 0 -and ($seList -contains 'HIP_VISIBLE_DEVICES=-1') -and (DupEnvNames $seList).Count -eq 0) "service -Cpu masks -Env BRILLIANCE_PPC=1 as Set-RunEnv does: $($r.Out)"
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
  $r = Serve @($profile, '-Install', '-WhatIf', '-Exe', $Exe, '-Name', 'bad/name')
  Check ($r.Rc -ne 0 -and (Has $r.Out 'a service name here is')) 'a bad service name is refused'
  $r = Serve @($profile, '-Manual')
  Check ($r.Rc -ne 0 -and (Has $r.Out 'go with -Install or -Uninstall')) '-Manual without -Install is refused'

  # ---- without elevation, a real -Install or -Uninstall stops before changing anything
  $admin = (New-Object Security.Principal.WindowsPrincipal ([Security.Principal.WindowsIdentity]::GetCurrent())).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
  if (-not $admin) {
    $r = Serve @($profile, '-Install', '-Exe', $Exe, '-Name', 'Brl-SvcTest')
    Check ($r.Rc -ne 0 -and (Has $r.Out 'needs an elevated shell')) "-Install unelevated is refused:`n$($r.Out)"
    $r = Serve @($profile, '-Uninstall', '-Name', 'Brl-SvcTest')
    Check ($r.Rc -ne 0 -and (Has $r.Out 'needs an elevated shell')) '-Uninstall unelevated is refused'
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
