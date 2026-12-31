#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: manage.py serve and the PowerShell shim -- the profile radiance reads, the listener and key it
  applies, the cards it chooses and reports, and -Background's log. No card is used.
.DESCRIPTION
  ctest runs it (win\tests\CMakeLists.txt) with the radiance.exe of the build tree:
    powershell -File win\tests\serve_launcher_test.ps1 -Exe build-win\hip\bin\radiance.exe
  The HIP runtime is never asked: BRILLIANCE_SERVE_TEST_DEVICES hands the launcher a device table
  (INDEX:BUS:INTEGRATED), and radiance runs only as --check, or with HIP_VISIBLE_DEVICES=-1 on a model
  that is not there. Exit 0 when every check holds, 1 otherwise (each failure printed).

    the profile    radiance is started on the profile itself (not a copy), so a reload rereads it
    the listener   -Listen, -Port and -ApiKey as radiance's own reader applies them, whatever the
                   profile's layout (flow mapping, comments, anchors, a server block at the end)
    the cards      -Bus (decimal, 0x, PCI address), -Device, the caller's mask, and the default that
                   hides an integrated GPU; selection by PCI bus; rank lines from radiance
                   literal comma lists at a 5.1 prompt, directly and through powershell.exe -File
    the log        -Background -Log with a bare file name
    the CPU        -Cpu: no card asked or shown, the host backend, the CPU kernels and no drafting
                   over any profile, in radiance's own reading; no CPU start without it
    the model      -Model over the profile's model: (one model, or -ModelName's of several)
    ERNIE's home   a profile whose kernels: names libr4d_ernie55 gets its plugin home first on the
                   search path, and no other profile does; a start without that home stops
    Qwen4's home   the same for libr4d_qwen4 (plugin\qwen4), RadianceQwen4's kernel library
    the plugins    a kernels: name with no library stops a start, named (-WhatIf warns); a
                   RADIANCE_HOME outside the package is warned about
#>
param([Parameter(Mandatory)][string]$Exe)
$ErrorActionPreference = 'Stop'
$serve = (Resolve-Path (Join-Path $PSScriptRoot '..\serve.ps1')).Path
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
# The machine on which the tests below run: the iGPU first, then four discrete cards, as on the test machine.
$red = '0:33:1,1:6:0,2:3:0,3:9:0,4:32:0'
# The manager runs directly except for the PowerShell compatibility checks. Every call
# gets a device table (default: the test machine's) and clean server variables unless it says otherwise.
# -InSession runs it as a person types `serve.ps1 ... 2>&1` at a Windows PowerShell 5.1 prompt: the
# redirect in the same session as the script, where a native command's stderr lines become
# ErrorRecords. (A separate powershell.exe -File never shows that: there the redirect is the
# process's.) Each ErrorRecord that reaches the caller is marked 'ERRORRECORD '.
# -PromptTail appends literal PowerShell syntax from the test case, so the prompt parser sees the
# commas and quotes. Without -InSession, that prompt calls powershell.exe -File instead.
function Serve([string[]]$a, [hashtable]$envSet = @{}, [string]$cwd = '', [switch]$InSession, [string]$PromptTail = '') {
  $all = @{ BRILLIANCE_SERVE_TEST_DEVICES = $red; HIP_VISIBLE_DEVICES = $null
            BRILLIANCE_SERVER_HOST = $null; BRILLIANCE_SERVER_PORT = $null; BRILLIANCE_SERVER_API_KEY = $null
            BRILLIANCE_DEVICE = $null; BRILLIANCE_SERVER_KERNELS = $null; BRILLIANCE_MODEL_SPECULATION = $null
            BRILLIANCE_MODEL_PATH = $null; BRILLIANCE_MODEL_NAME = $null }
  foreach ($k in $envSet.Keys) { $all[$k] = $envSet[$k] }
  $saved = @{}
  foreach ($k in $all.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $all[$k]) }
  $here = Get-Location
  try {
    if ($cwd) { Set-Location -LiteralPath $cwd }
    $ErrorActionPreference = 'Continue'
    if ($InSession -or $PromptTail) {
      # An option name stays bare, so it binds as the parameter; every value is quoted.
      $q = @($a | ForEach-Object { if ($_ -match '^-[A-Za-z]+$') { $_ } else { "'" + ($_ -replace "'", "''") + "'" } }) -join ' '
      $scriptPath = "'$($serve -replace "'", "''")'"
      $launch = if ($InSession) { "& $scriptPath" } else { "& powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $scriptPath" }
      $cmd = "$launch $q $PromptTail 2>&1 | ForEach-Object { if (`$_ -is [System.Management.Automation.ErrorRecord]) { 'ERRORRECORD ' + `$_ } else { `"`$_`" } }; exit `$LASTEXITCODE"
      $enc = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($cmd))
      $o = & powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -EncodedCommand $enc 2>&1 | ForEach-Object { "$_" }
    } else {
      $o = & $python -I -B $manager serve @a 2>&1 | ForEach-Object { "$_" }
    }
    return [pscustomobject]@{ Out = ($o -join "`n"); Rc = $LASTEXITCODE }
  } finally {
    Set-Location $here
    foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
  }
}
function Has([string]$text, [string]$part) { return $text.Contains($part) }
# Whitespace ignored: PowerShell wraps a thrown message at the host's width, so where a line breaks
# depends on the length of the paths in it (the scratch folder's), and a phrase can straddle a wrap.
function HasW([string]$text, [string]$part) { return ($text -replace '\s', '').Contains(($part -replace '\s', '')) }

$tmp = Join-Path ([IO.Path]::GetTempPath()) ("brl-serve-launcher-test-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory $tmp | Out-Null
try {
  $model = 'C:/nonexistent/a.rad'
  $estimateArgs = @('unused', '-EstimateDir', $tmp, '-Model', $model, '-Bus', '3')
  foreach ($flag in '-Fetch', '-Background', '-Cpu', '-Ppc') {
    $r = Serve ($estimateArgs + $flag)
    Check ($r.Rc -ne 0 -and (Has $r.Out 'GPU memory estimation takes a profile')) "estimate refuses $flag before launch:`n$($r.Out)"
  }
  $r = Serve $estimateArgs @{ BRILLIANCE_SERVE_TEST_NO_START = '1' }
  Check ($r.Rc -ne 0 -and (Has $r.Out 'disabled by BRILLIANCE_SERVE_TEST_NO_START')) "estimate honours the no-start fixture guard:`n$($r.Out)"
  # ======================================================================= the listener and the key
  # The profile layouts the old line rewrite misread; radiance's reader takes each the same way.
  $layouts = [ordered]@{
    'block, commented' = "# a profile`nserver:`n  host: 127.0.0.1   # loopback`n  # port: 1`n  port: 18371`nmodels:`n  a:`n    model: $model`n"
    'flow mapping'     = "server: {host: 127.0.0.1, port: 18371}  # inline`nmodels:`n  a:`n    model: $model`n"
    'server: comment'  = "server:   # the listener`n  host: 127.0.0.1`n  port: 18371`nmodels:`n  a:`n    model: $model`n"
    'anchor'           = "x-net: &net`n  host: 127.0.0.1`n  port: 18371`nserver:`n  <<: *net`nmodels:`n  a:`n    model: $model`n"
    'block at EOF'     = "models:`n  a:`n    model: $model`nserver:`n  host: 127.0.0.1`n  port: 18371"
  }
  $i = 0
  foreach ($name in $layouts.Keys) {
    $i++
    $p = Join-Path $tmp "layout $i.yaml"
    [IO.File]::WriteAllText($p, $layouts[$name])
    # as the file says
    $r = Serve @($p, '-WhatIf', '-Exe', $Exe)
    Check ($r.Rc -eq 0 -and (Has $r.Out 'radiance reads the profile as: host 127.0.0.1 (from server.host), port 18371 (from server.port), API key none')) "${name}: the file's listener:`n$($r.Out)"
    # what was asked, over it: what the launcher says it applied is what radiance reads
    $r = Serve @($p, '-WhatIf', '-Exe', $Exe, '-Listen', '0.0.0.0', '-Port', '18372', '-ApiKey', 'env:BRL_LAUNCHER_TEST_KEY') @{ BRL_LAUNCHER_TEST_KEY = 'k-test' }
    $o = $r.Out
    Check ($r.Rc -eq 0) "${name}: -WhatIf with overrides exits 0:`n$o"
    Check ((Has $o 'BRILLIANCE_SERVER_HOST=0.0.0.0') -and (Has $o 'BRILLIANCE_SERVER_PORT=18372') -and (Has $o 'BRILLIANCE_SERVER_API_KEY=env:BRL_LAUNCHER_TEST_KEY')) "${name}: the launcher names what it applies:`n$o"
    Check (Has $o 'radiance reads the profile as: host 0.0.0.0 (from environment (BRILLIANCE_SERVER_HOST)), port 18372 (from environment (BRILLIANCE_SERVER_PORT)), API key env BRL_LAUNCHER_TEST_KEY (environment (BRILLIANCE_SERVER_API_KEY))') "${name}: radiance reads what the launcher applied:`n$o"
    Check (-not (Has $o 'k-test')) "${name}: the key itself is never printed"
    # -Check reads the same way, through radiance
    $r = Serve @($p, '-Check', '-Exe', $Exe, '-Port', '18373', '-ApiKey', 'off')
    Check ($r.Rc -eq 0 -and (Has $r.Out 'server host 127.0.0.1 (server.host), port 18373 (environment (BRILLIANCE_SERVER_PORT)), api key none')) "${name}: -Check with -Port:`n$($r.Out)"
  }
  # Even with an error-only log, -Check reports the listener and its source without binding.
  $noHost = Join-Path $tmp 'no host.yaml'
  [IO.File]::WriteAllText($noHost, "models:`n  a:`n    model: $model`n")
  $r = Serve @($noHost, '-Cpu', '-Check', '-Exe', $Exe) @{ RADIANCE_LOG = 'error' }
  Check ($r.Rc -eq 0 -and (Has $r.Out 'server host 127.0.0.1 (default), port 8000 (default), api key none')) "omitted host uses loopback and names the default:`n$($r.Out)"
  $r = Serve @((Join-Path $tmp 'layout 1.yaml'), '-Cpu', '-Check', '-Exe', $Exe, '-Listen', '0.0.0.0')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'server host 0.0.0.0 (environment (BRILLIANCE_SERVER_HOST)), port 18371 (server.port), api key none') -and (Has $r.Out '(from -Listen; over the profile)')) "-Listen overrides the file and names its source:`n$($r.Out)"
  Check (-not (Has $r.Out 'listening beyond loopback with no API key')) '-Check does not print the startup warning'

  # a key in the file, turned off; the file's other keys stay
  $withKey = Join-Path $tmp 'with key.yaml'
  [IO.File]::WriteAllText($withKey, "server: {port: 18374, api-key: sk-in-the-file}`nmodels:`n  a:`n    model: $model`n")
  $r = Serve @($withKey, '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out 'API key in the file (server.api-key)') -and -not (Has $r.Out 'sk-in-the-file')) "the file's key, not shown:`n$($r.Out)"
  $r = Serve @($withKey, '-WhatIf', '-Exe', $Exe, '-ApiKey', 'off')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'port 18374 (from server.port), API key none')) "-ApiKey off over the file's key:`n$($r.Out)"
  # a value left in the caller's shell does not apply when nothing was asked
  $r = Serve @((Join-Path $tmp 'layout 1.yaml'), '-WhatIf', '-Exe', $Exe) @{ BRILLIANCE_SERVER_PORT = '9999' }
  Check ($r.Rc -eq 0 -and (Has $r.Out 'port 18371 (from server.port)') -and -not (Has $r.Out '9999')) "a stray BRILLIANCE_SERVER_PORT is cleared:`n$($r.Out)"
  # refusals
  $r = Serve @((Join-Path $tmp 'layout 1.yaml'), '-WhatIf', '-Exe', $Exe, '-ApiKey', 'sk-literal')
  Check ($r.Rc -ne 0 -and (Has $r.Out 'a key itself does not belong on a command line')) "a literal key is refused:`n$($r.Out)"
  $r = Serve @((Join-Path $tmp 'layout 1.yaml'), '-WhatIf', '-Exe', $Exe, '-Env', 'BRILLIANCE_SERVER_HOST=0.0.0.0')
  Check ($r.Rc -ne 0 -and (Has $r.Out '-Listen, -Port and -ApiKey')) "-Env BRILLIANCE_SERVER_HOST is refused:`n$($r.Out)"
  $bad = Join-Path $tmp 'bad.yaml'
  [IO.File]::WriteAllText($bad, "server:`n  hostt: 0.0.0.0`nmodels:`n  a:`n    model: $model`n")
  $r = Serve @($bad, '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out 'radiance refuses the profile') -and (Has $r.Out 'hostt')) "-WhatIf shows radiance's refusal:`n$($r.Out)"

  # ======================================================================= the profile itself
  # A real start, with a stub in radiance's place that prints what it was given.
  $stubDir = Join-Path $tmp 'stub bin'
  New-Item -ItemType Directory $stubDir | Out-Null
  $stub = Join-Path $stubDir 'radiance.cmd'
  [IO.File]::WriteAllText($stub, "@echo args=%*`r`n@set BRILLIANCE_SERVER_`r`n@echo mask=%HIP_VISIBLE_DEVICES%`r`n@echo resort=%BRILLIANCE_PPC_LAST_RESORT%`r`n@exit /b 0`r`n")
  $p1 = Join-Path $tmp 'layout 1.yaml'
  $r = Serve @($p1, '-Exe', $stub, '-Listen', '0.0.0.0', '-Bus', '3')
  $o = $r.Out
  Check ($r.Rc -eq 0) "a start exits with radiance's status:`n$o"
  Check (Has $o "args=--config `"$p1`"") "radiance is given the profile itself, not a copy:`n$o"
  Check ((Has $o 'BRILLIANCE_SERVER_HOST=0.0.0.0') -and -not (Has $o 'BRILLIANCE_SERVER_PORT=')) "radiance gets the asked override only:`n$o"
  Check (Has $o 'mask=2') "radiance gets the card's HIP index:`n$o"
  Check ((Has $o "radiance reads $p1 itself: to change a model while it runs") -and (Has $o $manager) -and (Has $o "reload -ProcessId")) "the start says which file a reload reads:`n$o"
  $r = Serve @($p1, '-WhatIf', '-Exe', $Exe)
  Check ((Has $r.Out "--config `"$p1`"") -and -not (Has $r.Out 'brilliance-layout')) "-WhatIf runs the profile itself, no Temp copy:`n$($r.Out)"

  # ======================================================================= ERNIE-5.5's plugin home
  # libr4d_ernie55 (plugin\ernie55) lives in a home of its own (radiance_home_ernie55 in a build tree,
  # share\radiance-ernie55 in a package). A profile whose kernels: list names it gets that home first on
  # the search path; a profile that does not (a commented mention included) is left as it was. A stub
  # tree stands in for the build: bin\radiance.cmd, radiance_home and the ERNIE home.
  $etree = Join-Path $tmp 'ernie tree'
  New-Item -ItemType Directory (Join-Path $etree 'bin'), (Join-Path $etree 'radiance_home\kernels'), (Join-Path $etree 'radiance_home_ernie55\kernels') | Out-Null
  $estub = Join-Path $etree 'bin\radiance.cmd'
  [IO.File]::WriteAllText($estub, "@if defined RADIANCE_HOME (echo home=%RADIANCE_HOME%) else (echo home=unset)`r`n@exit /b 0`r`n")
  $edll = Join-Path $etree 'radiance_home_ernie55\kernels\libr4d_ernie55.dll'
  foreach ($f in $edll, (Join-Path $etree 'radiance_home\kernels\libavx.dll'), (Join-Path $etree 'radiance_home\kernels\libref.dll'),
                 (Join-Path $etree 'radiance_home\kernels\libr4d.dll'), (Join-Path $etree 'radiance_home\kernels\spechub.dll')) {
    [IO.File]::WriteAllBytes($f, [byte[]]@(0))   # names only: the stub loads nothing (-Cpu asks for the CPU pair)
  }
  $ehome = (Resolve-Path -LiteralPath (Join-Path $etree 'radiance_home_ernie55')).Path
  $shome = (Resolve-Path -LiteralPath (Join-Path $etree 'radiance_home')).Path
  $pe = Join-Path $tmp 'ernie named.yaml'
  [IO.File]::WriteAllText($pe, "server:`n  host: 127.0.0.1`n  port: 18373`n  kernels: libr4d_ernie55,libr4d,spechub`nmodels:`n  a:`n    model: $model`n")
  $pn = Join-Path $tmp 'ernie not named.yaml'
  [IO.File]::WriteAllText($pn, "#   kernels: libr4d_ernie55,libr4d   a comment, not the list`nserver:`n  host: 127.0.0.1`n  port: 18373`n  kernels: libr4d,libref`nmodels:`n  a:`n    model: $model`n")
  $r = Serve @($pe, '-Exe', $estub, '-Bus', '3') @{ RADIANCE_HOME = $null }
  Check ($r.Rc -eq 0 -and (Has $r.Out "home=$ehome;$shome")) "a profile naming libr4d_ernie55 gets the ERNIE home ahead of the stock one:`n$($r.Out)"
  $r = Serve @($pe, '-Exe', $estub, '-Bus', '3') @{ RADIANCE_HOME = 'X:\stock home' }
  Check ($r.Rc -eq 0 -and (Has $r.Out "home=$ehome;X:\stock home")) "the ERNIE home goes ahead of the caller's RADIANCE_HOME:`n$($r.Out)"
  $r = Serve @($pn, '-Exe', $estub, '-Bus', '3') @{ RADIANCE_HOME = $null }
  Check ($r.Rc -eq 0 -and (Has $r.Out 'home=unset')) "a profile not naming libr4d_ernie55 leaves the search path alone:`n$($r.Out)"
  $checkpoint = Join-Path $tmp 'native checkpoint'
  New-Item -ItemType Directory -Path $checkpoint | Out-Null
  [IO.File]::WriteAllText((Join-Path $checkpoint 'config.json'), '{"model_type":"qwen3_asr"}')
  $r = Serve @('-Exe', $estub, '-Bus', '3', '-Model', $checkpoint)
  Check ($r.Rc -ne 0 -and (HasW $r.Out 'checkpoint folder')) "a configuration without weights cannot start"
  [IO.File]::WriteAllBytes((Join-Path $checkpoint 'model.safetensors'), [byte[]]@(0))
  $r = Serve @('-Exe', $estub, '-Bus', '3', '-Model', $checkpoint, '-Plugin', 'radiance')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'inference provider radiance for local-model')) "native folder without a preset: $($r.Out)"
  $r = Serve @($pn, '-Exe', $estub, '-Bus', '3', '-Model', $checkpoint) @{ RADIANCE_HOME = $null }
  Check ($r.Rc -eq 0 -and (Has $r.Out 'inference provider radiance for a')) "a local checkpoint reports its provider:`n$($r.Out)"
  $rawInput = Join-Path $tmp 'source.gguf'
  [IO.File]::WriteAllText($rawInput, 'GGUF')
  $r = Serve @($pn, '-Exe', $estub, '-Bus', '3', '-Model', $rawInput) @{ RADIANCE_HOME = $null }
  Check ($r.Rc -ne 0 -and (HasW $r.Out 'Raw GGUF input must be packed')) "a raw GGUF cannot bypass the resolver via a preset:`n$($r.Out)"
  Remove-Item -LiteralPath $edll
  $r = Serve @($pe, '-Exe', $estub, '-Bus', '3') @{ RADIANCE_HOME = $null }
  Check ($r.Rc -ne 0 -and (Has $r.Out 'no ERNIE-5.5 plugin home') -and -not (Has $r.Out 'home=')) "a start without the ERNIE home stops before radiance:`n$($r.Out)"
  $r = Serve @($pe, '-Exe', $estub, '-Cpu') @{ RADIANCE_HOME = $null }
  Check ($r.Rc -eq 0 -and -not (Has $r.Out 'no ERNIE-5.5 plugin home')) "-Cpu needs no ERNIE home:`n$($r.Out)"

  # ======================================================================= RadianceQwen4's plugin home
  # libr4d_qwen4 (plugin\qwen4) lives in a home of its own the same way (radiance_home_qwen4 in a build
  # tree, share\radiance-qwen4 in a package). The ERNIE stub tree serves, with a Qwen4 home beside it.
  New-Item -ItemType Directory (Join-Path $etree 'radiance_home_qwen4\kernels') | Out-Null
  $qdll = Join-Path $etree 'radiance_home_qwen4\kernels\libr4d_qwen4.dll'
  [IO.File]::WriteAllBytes($qdll, [byte[]]@(0))
  $qhome = (Resolve-Path -LiteralPath (Join-Path $etree 'radiance_home_qwen4')).Path
  $pq = Join-Path $tmp 'qwen4 named.yaml'
  [IO.File]::WriteAllText($pq, "server:`n  host: 127.0.0.1`n  port: 18373`n  kernels: libr4d_qwen4,libr4d,spechub`nmodels:`n  a:`n    model: $model`n")
  $r = Serve @($pq, '-Exe', $estub, '-Bus', '3') @{ RADIANCE_HOME = $null }
  Check ($r.Rc -eq 0 -and (Has $r.Out "home=$qhome;$shome")) "a profile naming libr4d_qwen4 gets the Qwen4 home ahead of the stock one:`n$($r.Out)"
  $r = Serve @($pn, '-Exe', $estub, '-Bus', '3') @{ RADIANCE_HOME = $null }
  Check ($r.Rc -eq 0 -and (Has $r.Out 'home=unset')) "a profile not naming libr4d_qwen4 leaves the search path alone:`n$($r.Out)"
  Remove-Item -LiteralPath $qdll
  $r = Serve @($pq, '-Exe', $estub, '-Bus', '3') @{ RADIANCE_HOME = $null }
  Check ($r.Rc -ne 0 -and (Has $r.Out 'no RadianceQwen4 plugin home') -and -not (Has $r.Out 'home=')) "a start without the Qwen4 home stops before radiance:`n$($r.Out)"

  $castProfile = Join-Path $tmp 'opencast named.yaml'
  [IO.File]::WriteAllText($castProfile, [IO.File]::ReadAllText($pq).Replace('libr4d_qwen4','opencast'))
  $castHome = Join-Path $etree 'share\radiance-opencast'
  New-Item -ItemType Directory (Join-Path $castHome 'kernels') -Force | Out-Null
  [IO.File]::WriteAllText((Join-Path $castHome 'kernels\opencast.dll'), '')
  $r = Serve @($castProfile, '-Exe', $estub, '-Bus', '3') @{ RADIANCE_HOME = $null }
  Check ($r.Rc -eq 0 -and (Has $r.Out "home=$castHome;$shome")) "OpenCast gets its package home first: $($r.Out)"
  $r = Serve @($castProfile, '-Exe', $estub, '-Cpu') @{ RADIANCE_HOME = $null }
  Check ($r.Rc -eq 0 -and -not (Has $r.Out "home=$castHome")) "CPU leaves out OpenCast: $($r.Out)"
  Remove-Item -LiteralPath (Join-Path $castHome 'kernels\opencast.dll')
  $r = Serve @($castProfile, '-Exe', $estub, '-Bus', '3') @{ RADIANCE_HOME = $null }
  Check ($r.Rc -ne 0 -and (HasW $r.Out 'no RadianceOpenCast plugin home')) "missing OpenCast stops the start: $($r.Out)"

  # Only a profile option opts into the alternate architecture. Both DLLs
  # must come from that home, even when another home has the same filename.
  $loopProfile = Join-Path $tmp 'loop.yaml'
  $loopText = "server:`n  port: 18373`nmodels:`n  a:`n    model: $model`n    plugin-options:`n      qwen4exp_fp8:`n        looper-mode: flash-next`n"
  [IO.File]::WriteAllText($loopProfile, $loopText)
  $r = Serve @($loopProfile, '-Exe', $estub, '-WhatIf') @{ RADIANCE_HOME = $null }
  Check ($r.Rc -ne 0 -and (HasW $r.Out 'no Looper plugin home')) "missing shadow stops the preview:`n$($r.Out)"
  $loopHome = Join-Path $etree 'radiance_home_looper'
  New-Item -ItemType Directory (Join-Path $loopHome 'architectures'), (Join-Path $loopHome 'kernels') | Out-Null
  [IO.File]::WriteAllText((Join-Path $loopHome 'architectures\qwen4exp_fp8.dll'), '')
  $r = Serve @($loopProfile, '-Exe', $estub, '-Bus', '3') @{ RADIANCE_HOME = $null }
  Check ($r.Rc -ne 0 -and (HasW $r.Out 'needs kernels\loopk.dll')) "incomplete Looper home refused:`n$($r.Out)"
  [IO.File]::WriteAllText((Join-Path $loopHome 'kernels\loopk.dll'), '')
  foreach ($mode in 'flash-next','hc-cascade','off') {
    [IO.File]::WriteAllText($loopProfile, $loopText.Replace('flash-next', $mode))
    $r = Serve @($loopProfile, '-Exe', $estub, '-Bus', '3') @{ RADIANCE_HOME = $null }
    Check ($r.Rc -eq 0 -and (Has $r.Out "home=$loopHome;$shome")) "Looper $mode selects the shadow ahead of stock:`n$($r.Out)"
  }
  $explicit = $loopText.Replace('  port:', "  kernels: libr4d,spechub`n  port:")
  [IO.File]::WriteAllText($loopProfile, $explicit)
  $r = Serve @($loopProfile, '-Exe', $estub, '-WhatIf') @{ RADIANCE_HOME = $null }
  Check ((Has $r.Out 'BRILLIANCE_SERVER_KERNELS=libr4d,spechub,loopk') -and
         (Has $r.Out "RADIANCE_HOME=$loopHome;$shome")) "explicit list keeps support kernels and adds loopk:`n$($r.Out)"
  [IO.File]::WriteAllText($loopProfile, "# looper-mode: flash-next`n" + [IO.File]::ReadAllText($pn))
  $r = Serve @($loopProfile, '-Exe', $estub, '-Bus', '3') @{ RADIANCE_HOME = $null }
  Check ($r.Rc -eq 0 -and (Has $r.Out 'home=unset')) "commented Looper options leave stock alone:`n$($r.Out)"
  [IO.File]::WriteAllText($loopProfile, [IO.File]::ReadAllText($pn).Replace('libr4d,libref','libr4d,loopk'))
  $r = Serve @($loopProfile, '-Exe', $estub, '-Bus', '3') @{ RADIANCE_HOME = $null }
  Check ($r.Rc -ne 0 -and (HasW $r.Out 'loopk requires a Looper profile')) "a bare loopk cannot select the shadow:`n$($r.Out)"
  $rdna3 = Join-Path $etree 'rdna3'
  New-Item -ItemType Directory (Join-Path $rdna3 'kernels') | Out-Null
  [IO.File]::WriteAllText((Join-Path $rdna3 'kernels\libr3d.dll'), '')
  [IO.File]::WriteAllText($loopProfile, $loopText)
  $r = Serve @($loopProfile, '-Exe', $estub, '-Bus', '3') @{ RADIANCE_HOME = $rdna3 }
  Check ($r.Rc -ne 0 -and (HasW $r.Out 'require RDNA4')) "host reference rows cannot serve a Looper GPU profile:`n$($r.Out)"

  # ======================================================================= the kernel plugins named (plugload-2612)
  # radiance only warns when a kernels: name matches no library, and loads on without it. The manager
  # stops a start first, naming the plugin; -WhatIf and -Check warn. A search path with a home that is
  # not there is not judged. A RADIANCE_HOME outside this Brilliance is warned about.
  $rxProfile = Join-Path $tmp 'rx7900.yaml'
  [IO.File]::WriteAllText($rxProfile, "server:`n  kernels: libr3d`nmodels:`n  a:`n    model: $model`n")
  $r = Serve @($rxProfile, '-Exe', $estub, '-Bus', '3') @{ RADIANCE_HOME = $null }
  Check ($r.Rc -ne 0 -and (HasW $r.Out 'source build') -and (HasW $r.Out 'libr3d.dll') -and
         (HasW $r.Out 'gfx1100') -and (HasW $r.Out 'gfx1101') -and (HasW $r.Out 'gfx1102') -and
         (HasW $r.Out '7650 GRE') -and
         -not (HasW $r.Out 'Extract the whole Brilliance ZIP again')) "RX 7900 on an RDNA4 package explains the source build:`n$($r.Out)"

  $pk = Join-Path $tmp 'ktq named.yaml'
  [IO.File]::WriteAllText($pk, "server:`n  host: 127.0.0.1`n  port: 18373`n  kernels: libr4d,ktqi`nmodels:`n  a:`n    model: $model`n")
  $r = Serve @($pk, '-Exe', $estub, '-Bus', '3') @{ RADIANCE_HOME = $null }
  Check ($r.Rc -ne 0 -and (HasW $r.Out 'needs the kernel plugin ktqi (ktqi.dll in its kernels: list)') -and (HasW $r.Out 'Extract the whole Brilliance ZIP again') -and
         -not (Has $r.Out 'home=')) "a kernel plugin that is not there stops the start, named:`n$($r.Out)"
  $r = Serve @($pk, '-Exe', $estub, '-Bus', '3', '-WhatIf') @{ RADIANCE_HOME = $null }
  Check ($r.Rc -eq 0 -and (HasW $r.Out 'needs the kernel plugin ktqi') -and (HasW $r.Out 'a start would stop here')) "-WhatIf warns about it:`n$($r.Out)"
  $r = Serve @($pk, '-Exe', $estub, '-Bus', '3') @{ RADIANCE_HOME = 'X:\not here' }
  Check ($r.Rc -eq 0 -and -not (Has $r.Out 'needs the kernel plugin') -and (Has $r.Out 'WARNING: RADIANCE_HOME is set (X:\not here)')) "a home that is not there is not judged, and a foreign RADIANCE_HOME is warned about:`n$($r.Out)"
  [IO.File]::WriteAllBytes((Join-Path $etree 'radiance_home\kernels\ktqi.dll'), [byte[]]@(0))
  $r = Serve @($pk, '-Exe', $estub, '-Bus', '3') @{ RADIANCE_HOME = $null }
  Check ($r.Rc -eq 0 -and (Has $r.Out 'home=unset') -and -not (Has $r.Out 'needs the kernel plugin')) "every named plugin here: the start goes on:`n$($r.Out)"
  $r = Serve @($pk, '-Exe', $estub, '-Bus', '3') @{ RADIANCE_HOME = $shome }
  Check ($r.Rc -eq 0 -and -not (Has $r.Out 'RADIANCE_HOME is set')) "a RADIANCE_HOME inside this Brilliance is not warned about:`n$($r.Out)"

  # Drive the source launcher against a separate package. Neither its own
  # layout nor a stray build tree beside the executable should supply DLLs.
  $pkg = Join-Path $tmp 'split package'
  $pkgBin = Join-Path $pkg 'bin'
  $pkgStub = Join-Path $pkgBin 'radiance.cmd'
  $stock = Join-Path $pkg 'share\radiance'
  $ktq = Join-Path $pkg 'share\radiance-ktq'
  [void][IO.Directory]::CreateDirectory($pkgBin)
  [IO.File]::WriteAllText($pkgStub, "@echo I radiance: server host 127.0.0.1 (stub), port 18373 (stub), api key none`r`n" + [IO.File]::ReadAllText($estub))
  Copy-Item -LiteralPath $shome -Destination (Join-Path $pkg 'radiance_home') -Recurse
  [void][IO.Directory]::CreateDirectory("$stock\kernels")
  foreach ($dll in 'libr4d', 'libavx', 'libref', 'libgeneric', 'spechub') {
    [IO.File]::WriteAllBytes("$stock\kernels\$dll.dll", [byte[]]@(0))
  }
  # Direct activation checks are in serve_decisions_test.py.
  $catalogPath = Join-Path $PSScriptRoot '..\cmake\package.tsv'
  $catalog = Import-Csv -LiteralPath $catalogPath -Delimiter "`t"
  [void][IO.Directory]::CreateDirectory("$pkg\libexec\brilliance")
  Copy-Item -LiteralPath $catalogPath -Destination "$pkg\libexec\brilliance"
  foreach ($row in $catalog | Where-Object project -eq 'ktq') {
    $folder = Join-Path $pkg "share\$($row.install_home)\$($row.kind)"
    [void][IO.Directory]::CreateDirectory($folder)
    foreach ($file in $row.files -split '\s+') { [IO.File]::WriteAllBytes("$folder\$file", [byte[]]@(0)) }
  }
  $fleet = Join-Path $tmp 'two models.yaml'
  [IO.File]::WriteAllText($fleet, ([IO.File]::ReadAllText($pk) + "  b:`n    model: C:/nonexistent/b.rad`n"))
  $r = Serve @($fleet, '-Exe', $pkgStub, '-Bus', '3') @{ RADIANCE_HOME = $null }
  Check ($r.Rc -eq 0 -and (Has $r.Out "home=$ktq;$stock") -and -not (Has $r.Out 'BRILLIANCE_SERVER_KERNELS=')) "fleet selects only KTQ and stock, keeping the profile order:`n$($r.Out)"
  $r = Serve @($fleet, '-Exe', $pkgStub, '-Bus', '3', '-Install', '-WhatIf') @{ RADIANCE_HOME = $shome }
  $servicePlan = @($r.Out -split "`n" | Where-Object { $_ -match 'Set registry Environment \(REG_MULTI_SZ\)' }) -join ''
  Check ($r.Rc -eq 0 -and ($servicePlan.EndsWith("RADIANCE_HOME=$ktq;$stock"))) "service plan uses the split package, ignoring the installer's shell:`n$($r.Out)"
  $r = Serve @($pk, '-Exe', $pkgStub, '-Bus', '3', '-Env', "RADIANCE_HOME=$shome") @{ RADIANCE_HOME = 'X:\other' }
  Check ($r.Rc -eq 0 -and (Has $r.Out "home=$shome")) "explicit home overrides package and shell:`n$($r.Out)"

  # Each NemoChonk opt-in resolves by short name. The two stock architectures
  # are distinct even though they share nano_r4d and the container arch tag.
  $nemoFile = Join-Path $tmp 'stand-in.rad'
  [IO.File]::WriteAllBytes($nemoFile, [byte[]]@(0))
  [void][IO.Directory]::CreateDirectory((Join-Path $shome 'architectures'))
  foreach ($dll in 'libr4d_nemochonk', 'nano_r4d', 'libgeneric') {
    [IO.File]::WriteAllBytes((Join-Path $shome "kernels\$dll.dll"), [byte[]]@(0))
  }
  foreach ($case in @(
    @{ Name = 'nemochonk-flash-4card'; Arch = 'mistrallarge5'; Buses = '3,6,9,32' }
    @{ Name = 'nemochonk-nano-ktq-2card'; Arch = 'nemochonk_ktq'; Buses = '3,9' }
  )) {
    $nemoArgs = @($case.Name, '-Exe', $estub, '-Model', $nemoFile, '-Bus', $case.Buses)
    $r = Serve $nemoArgs @{ RADIANCE_HOME = $null }
    Check ($r.Rc -ne 0 -and (HasW $r.Out "needs the architecture plugin $($case.Arch).dll") -and
           -not (Has $r.Out 'home=')) "$($case.Name) missing architecture stops before launch:`n$($r.Out)"
    [IO.File]::WriteAllBytes((Join-Path $shome "architectures\$($case.Arch).dll"), [byte[]]@(0))
    $r = Serve $nemoArgs @{ RADIANCE_HOME = $null }
    Check ($r.Rc -eq 0 -and (Has $r.Out 'home=unset')) "$($case.Name) uses the stock home:`n$($r.Out)"
  }

  # No fetch directive, so reaching its diagnostic proves preflight passed without a transfer.
  $mesh = Join-Path $etree 'radiance_home_mesh'
  foreach ($sub in 'architectures', 'kernels') {
    [void][IO.Directory]::CreateDirectory((Join-Path $mesh $sub))
  }
  [IO.File]::WriteAllBytes((Join-Path $mesh 'architectures\mistrallarge5.dll'), [byte[]]@(0))
  $meshYaml = Join-Path $tmp 'mesh.yaml'
  [IO.File]::WriteAllText($meshYaml, "# brilliance-plugin: mesh" + [Environment]::NewLine +
      [IO.File]::ReadAllText($pe).Replace('libr4d_ernie55,libr4d,spechub', 'libr4d_mesh,nano_r4d,libr4d'))
  $meshArgs = @($meshYaml, '-Exe', $estub, '-Bus', '3', '-Fetch')
  $r = Serve $meshArgs @{ RADIANCE_HOME = $null }
  Check ($r.Rc -ne 0 -and (HasW $r.Out 'needs the kernel plugin libr4d_mesh')) "missing mesh kernel blocks fetch: $($r.Out)"
  [IO.File]::WriteAllBytes((Join-Path $mesh 'kernels\libr4d_mesh.dll'), [byte[]]@(0))
  $r = Serve $meshArgs @{ RADIANCE_HOME = $null }
  Check ($r.Rc -ne 0 -and (HasW $r.Out "has no '# brilliance-fetch:")) "mesh and stock kernels found before fetch: $($r.Out)"

  # ======================================================================= a caller's 2>&1 (5.1)
  # serve.ps1 ... -Check 2>&1 at a 5.1 prompt: radiance writes its lines to stderr, which used to
  # stop the script at the first one with a NativeCommandError (the alpha.4 walkthrough). Now its
  # lines arrive as text, and the exit code is radiance's.
  $r = Serve @($p1, '-Check', '-Exe', $Exe) -InSession
  Check ($r.Rc -eq 0) "-Check 2>&1 in the caller's session exits 0:`n$($r.Out)"
  Check ((Has $r.Out "I $($p1): model a = $model") -and -not (Has $r.Out 'ERRORRECORD') -and -not (Has $r.Out 'NativeCommandError')) "-Check 2>&1: radiance's lines as text, no error record:`n$($r.Out)"
  $r = Serve @((Join-Path $tmp 'not there.yaml'), '-Check', '-Exe', $Exe) -InSession
  Check ($r.Rc -ne 0 -and -not (Has $r.Out 'NativeCommandError')) "-Check 2>&1 on a refused profile exits nonzero with radiance's words:`n$($r.Out)"
  # A start under the same redirect: a server's stderr line no longer ends the launcher while the
  # server runs on; its later lines and its exit code come through.
  $stub2 = Join-Path $stubDir 'radiance-stderr.cmd'
  $rankLine = 'I   card 0000:03:00.0  rank 0 (device 0)  0x1002:0x7551 "AMD Radeon AI PRO R9700"  31.86 GiB VRAM  NUMA -1  driver amduw23g-205499-ac7b5433'
  [IO.File]::WriteAllText($stub2, "@echo first line, on stderr 1>&2`r`n@echo second line, on stdout`r`n@echo $rankLine 1>&2`r`n@echo third line, on stderr 1>&2`r`n@exit /b 7`r`n")
  $r = Serve @($p1, '-Exe', $stub2, '-Bus', '3') -InSession
  Check ($r.Rc -eq 7 -and (Has $r.Out 'second line, on stdout') -and (Has $r.Out 'third line, on stderr') -and -not (Has $r.Out 'NativeCommandError')) "a start under 2>&1 runs radiance to its end and returns its status:`n$($r.Out)"
  Check ((Has $r.Out $rankLine) -and (Has $r.Out 'HIP ordinal 2 before masking')) "the foreground shows radiance's rank row and identifies the preflight ordinal:`n$($r.Out)"
  # -Install: the service runs a copy of the profile as it is, overrides in its environment
  $r = Serve @($p1, '-Install', '-WhatIf', '-Exe', $Exe, '-Name', 'Brl-LaunchTest', '-Bus', '9', '-Listen', '0.0.0.0', '-ApiKey', 'off') @{ BRILLIANCE_HF_CACHE = $null }
  $o = $r.Out
  Check ($r.Rc -eq 0) "-Install -WhatIf exits 0:`n$o"
  foreach ($l in ($layouts['block, commented'].TrimEnd("`n") -split "`n")) { Check (Has $o "| $l") "the service's YAML is the profile ('$l'):`n$o" }
  Check (Has $o "Set registry Environment (REG_MULTI_SZ) for Brl-LaunchTest: HIP_VISIBLE_DEVICES=3, BRILLIANCE_SERVER_HOST=0.0.0.0, BRILLIANCE_SERVER_API_KEY=off") "the card and the overrides in the service environment:`n$o"
  Check (Has $o 'the service will listen on 0.0.0.0 port 18371 (host from environment (BRILLIANCE_SERVER_HOST), port from server.port), no API key') "-Install says what radiance will listen on:`n$o"
  # A profile named with a dot keeps all of its name in the service's (ltx-2.5-1card, not ltx-2).
  # Given bare, as `serve.ps1 ltx-2.5-1card` is; here a file of that name in the current folder.
  $dotted = Join-Path $tmp 'ltx-2.5-1card'
  Copy-Item $p1 $dotted
  $r = Serve @('ltx-2.5-1card', '-Install', '-WhatIf', '-Exe', $Exe) @{ BRILLIANCE_HF_CACHE = $null } $tmp
  Check ($r.Rc -eq 0 -and (Has $r.Out 'create Brilliance-ltx-2.5-1card ') -and -not (Has $r.Out 'Brilliance-ltx-2 ')) "a dotted profile name is the service's whole:`n$($r.Out)"
  $r = Serve @($withKey, '-Install', '-WhatIf', '-Exe', $Exe, '-ApiKey', 'off')
  Check ($r.Rc -ne 0 -and (Has $r.Out 'holds an API key itself')) "a profile with a key is refused for a service even with -ApiKey off (the copy would hold it):`n$($r.Out)"

  # ======================================================================= the cards
  # A PowerShell prompt passes unquoted comma lists to a script as arrays, but joins them into
  # one comma string for powershell.exe -File. The profile path contains a space in either form.
  foreach ($inSession in $true, $false) {
    $entry = if ($inSession) { 'direct prompt' } else { 'powershell.exe -File from a prompt' }
    foreach ($pick in "-Bus 3,9", "-Bus '3,9'", "-Device 2,3", "-Device '2,3'") {
      $r = Serve @($p1, '-WhatIf', '-Exe', $Exe) -InSession:$inSession -PromptTail $pick
      $cards = [regex]::Matches($r.Out, '(?m)^serve: +selected PCI bus (\d+) \(')
      $buses = @($cards | ForEach-Object { $_.Groups[1].Value } | Sort-Object) -join ','
      Check ($r.Rc -eq 0 -and $buses -eq '3,9' -and $r.Out -match '(?m)^ +HIP_VISIBLE_DEVICES=2,3$' -and
             (Has $r.Out 'nothing was started') -and (Has $r.Out "--config `"$p1`"")) "$entry ${pick}:`n$($r.Out)"
    }
    foreach ($case in @(@('-Bus 3,5', 'no HIP device on PCI bus 5'),
                        @('-Cpu -Bus 3,9', '-Cpu uses no GPU: it takes neither -Bus nor -Device'),
                        @('-Cpu -Device 2,3', '-Cpu uses no GPU: it takes neither -Bus nor -Device'))) {
      $r = Serve @($p1, '-WhatIf', '-Exe', $Exe) -InSession:$inSession -PromptTail $case[0]
      Check ($r.Rc -ne 0 -and (Has $r.Out $case[1])) "$entry $($case[0]) is refused:`n$($r.Out)"
    }
  }
  $r = Serve @($p1, '-WhatIf', '-Exe', $Exe)
  $o = $r.Out
  Check (Has $o 'HIP_VISIBLE_DEVICES=1,2,3,4') "no -Bus: the discrete cards, the iGPU hidden:`n$o"
  Check ((Has $o 'selected PCI bus 6 (0x06), HIP ordinal 1 before masking') -and
         (Has $o 'selected PCI bus 32 (0x20), HIP ordinal 4 before masking')) "the selected devices, by bus:`n$o"
  Check ($o -notmatch '(?m)^serve:\s+card \d+ =|\brank \d+') "-WhatIf does not predict device or rank positions:`n$o"
  Check (Has $o 'hidden from HIP: PCI bus 33 (0x21), integrated') "the hidden iGPU is named:`n$o"
  Check (Has $o '4 visible cards: elastic memory (VMM) is off by default') "the visible-device effect:`n$o"
  foreach ($c in @(@('3', '2', 'selected PCI bus 3 (0x03), HIP ordinal 2'), @('0x20', '4', 'selected PCI bus 32 (0x20)'),
                   @('0000:09:00.0', '3', 'selected PCI bus 9 (0x09)'), @('9,3', '3,2', 'selected PCI bus 3 (0x03), HIP ordinal 2'))) {
    $r = Serve @($p1, '-WhatIf', '-Exe', $Exe, '-Bus', $c[0])
    Check ($r.Rc -eq 0 -and (Has $r.Out "HIP_VISIBLE_DEVICES=$($c[1])") -and (Has $r.Out $c[2])) "-Bus $($c[0]):`n$($r.Out)"
  }
  $r = Serve @($p1, '-WhatIf', '-Exe', $Exe, '-Bus', '3')
  Check ((Has $r.Out 'one visible card: elastic memory (VMM) can be on') -and (Has $r.Out 'hidden from HIP: PCI bus 33 (0x21), integrated; PCI bus 6')) "one card by bus:`n$($r.Out)"
  # the common one-card machine: an iGPU and one card, no -Bus needed
  $r = Serve @($p1, '-WhatIf', '-Exe', $Exe) @{ BRILLIANCE_SERVE_TEST_DEVICES = '0:33:1,1:3:0' }
  Check ((Has $r.Out 'HIP_VISIBLE_DEVICES=1') -and (Has $r.Out 'selected PCI bus 3 (0x03), HIP ordinal 1') -and (Has $r.Out 'one visible card')) "an iGPU and one card:`n$($r.Out)"
  # no iGPU: nothing to hide, no mask
  $r = Serve @($p1, '-WhatIf', '-Exe', $Exe) @{ BRILLIANCE_SERVE_TEST_DEVICES = '0:3:0' }
  Check ((Has $r.Out 'HIP_VISIBLE_DEVICES not set') -and (Has $r.Out 'selected PCI bus 3 (0x03), HIP ordinal 0')) "one card, no iGPU:`n$($r.Out)"
  # the caller's mask stands (HIP is asked through it, so a card it hides is not asked about), and its
  # effect is shown
  $r = Serve @($p1, '-WhatIf', '-Exe', $Exe) @{ HIP_VISIBLE_DEVICES = '0,2' }
  Check ((Has $r.Out 'HIP_VISIBLE_DEVICES as this shell set it') -and (Has $r.Out "selected PCI bus 33 (0x21), integrated, HIP ordinal 0 with the caller's mask") -and
         (Has $r.Out "selected PCI bus 3 (0x03), HIP ordinal 1 with the caller's mask") -and -not (Has $r.Out 'hidden from HIP') -and
         (Has $r.Out 'the integrated GPU is visible')) "the caller's mask, iGPU visible:`n$($r.Out)"
  # every card hidden: shown, and refused -- a CPU start is never made unasked
  $r = Serve @($p1, '-WhatIf', '-Exe', $Exe) @{ HIP_VISIBLE_DEVICES = '-1' }
  Check ((Has $r.Out 'HIP_VISIBLE_DEVICES=-1') -and (Has $r.Out 'radiance sees no card')) "the caller hides every card:`n$($r.Out)"
  Check ($r.Rc -ne 0 -and (Has $r.Out 'never done unasked: to serve on the CPU, add -Cpu')) "no card and no -Cpu is refused:`n$($r.Out)"
  $r = Serve @($p1, '-Exe', $stub, '-Device', '-1')
  Check ($r.Rc -ne 0 -and -not (Has $r.Out 'args=') -and (Has $r.Out 'add -Cpu')) "-Device -1 does not start radiance on the CPU:`n$($r.Out)"
  $r = Serve @($p1, '-WhatIf', '-Exe', $Exe, '-Device', '3')
  Check ((Has $r.Out 'HIP_VISIBLE_DEVICES=3') -and (Has $r.Out 'selected PCI bus 9 (0x09), HIP ordinal 3 before masking')) "-Device by HIP index:`n$($r.Out)"
  # refusals, and no HIP at all
  $r = Serve @($p1, '-WhatIf', '-Exe', $Exe, '-Bus', '5')
  Check ($r.Rc -ne 0 -and (Has $r.Out 'no HIP device on PCI bus 5') -and (Has $r.Out 'PCI bus 33 (0x21), integrated')) "a bus with no card:`n$($r.Out)"
  $r = Serve @($p1, '-WhatIf', '-Exe', $Exe, '-Bus', 'three')
  Check ($r.Rc -ne 0 -and (Has $r.Out 'a PCI bus is a decimal number')) "a bus that is not a number:`n$($r.Out)"
  $r = Serve @($p1, '-WhatIf', '-Exe', $Exe) @{ BRILLIANCE_SERVE_TEST_DEVICES = 'none' }
  Check ($r.Rc -eq 0 -and (Has $r.Out 'the PCI buses are unknown here')) "no HIP runtime: a start still goes ahead:`n$($r.Out)"
  $r = Serve @($p1, '-WhatIf', '-Exe', $Exe, '-Bus', '3') @{ BRILLIANCE_SERVE_TEST_DEVICES = 'none' }
  Check ($r.Rc -ne 0 -and (Has $r.Out '-Bus needs the HIP runtime')) "no HIP runtime: -Bus is refused:`n$($r.Out)"

  # ======================================================================= -Cpu
  # A profile that asks for card kernels and a drafter, and n-gram drafting: -Cpu replaces all three
  # in radiance's own reading of it, and names the source of each.
  $cardy = Join-Path $tmp 'cardy.yaml'
  [IO.File]::WriteAllText($cardy, "server:`n  port: 18376`n  kernels: libr4d,libref`ndefaults:`n  num-speculative-tokens: 7`nmodels:`n  a:`n    model: $model`n  b:`n    model: $model`n    num-speculative-tokens: 4`n    spec-ngram: 4`n")
  $r = Serve @($cardy, '-Cpu', '-WhatIf', '-Exe', $Exe)
  $o = $r.Out
  Check ($r.Rc -eq 0) "-Cpu -WhatIf exits 0:`n$o"
  Check ((Has $o 'cards (-Cpu): HIP_VISIBLE_DEVICES=-1') -and (Has $o 'no GPU: radiance serves on the CPU') -and -not (Has $o 'PCI bus')) "-Cpu shows no card and asks HIP about none:`n$o"
  Check ((Has $o 'BRILLIANCE_DEVICE=host') -and (Has $o 'BRILLIANCE_SERVER_KERNELS=libavx,libref') -and (Has $o 'BRILLIANCE_MODEL_SPECULATION=off')) "-Cpu names what it applies:`n$o"
  Check (Has $o 'radiance reads: device host: the CPU only, HIP not asked (environment (BRILLIANCE_DEVICE))') "radiance takes the host backend:`n$o"
  Check (Has $o 'radiance reads: kernels libavx,libref (environment (BRILLIANCE_SERVER_KERNELS))') "the CPU kernels over the profile's own list:`n$o"
  Check ((Has $o 'model a: model from models.a.model, num-speculative-tokens 0 (environment (BRILLIANCE_MODEL_SPECULATION))') -and
         (Has $o 'model b: model from models.b.model, num-speculative-tokens 0 (environment (BRILLIANCE_MODEL_SPECULATION))')) "no drafting for every model, n-gram drafting dropped:`n$o"
  $r = Serve @($cardy, '-WhatIf', '-Exe', $Exe)
  Check ((Has $r.Out 'kernels libr4d,libref (server.kernels)') -and (Has $r.Out 'num-speculative-tokens 7 (defaults.num-speculative-tokens)')) "without -Cpu the profile's own settings stand:`n$($r.Out)"
  # a start: the stand-in radiance gets the mask and the settings; a stray value in the shell does not
  $r = Serve @($p1, '-Exe', $stub, '-Cpu') @{ HIP_VISIBLE_DEVICES = '2' }
  Check ($r.Rc -eq 0 -and (Has $r.Out 'mask=-1') -and (Has $r.Out 'BRILLIANCE_SERVER_KERNELS=libavx,libref')) "a -Cpu start hides every card:`n$($r.Out)"
  $r = Serve @($p1, '-Exe', $stub, '-Bus', '3') @{ BRILLIANCE_SERVER_KERNELS = 'libavx' }
  Check ($r.Rc -eq 0 -and -not (Has $r.Out 'BRILLIANCE_SERVER_KERNELS')) "a stray BRILLIANCE_SERVER_KERNELS is cleared:`n$($r.Out)"
  # -Check through radiance; the service
  $r = Serve @($cardy, '-Cpu', '-Check', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out 'device host: the CPU only') -and (Has $r.Out 'kernels libavx,libref (environment (BRILLIANCE_SERVER_KERNELS))')) "-Cpu -Check:`n$($r.Out)"
  $r = Serve @($p1, '-Install', '-WhatIf', '-Exe', $Exe, '-Name', 'Brl-LaunchTest', '-Cpu') @{ BRILLIANCE_HF_CACHE = $null }
  Check ($r.Rc -eq 0 -and (Has $r.Out "Set registry Environment (REG_MULTI_SZ) for Brl-LaunchTest: HIP_VISIBLE_DEVICES=-1, BRILLIANCE_DEVICE=host, BRILLIANCE_SERVER_KERNELS=libavx,libref, BRILLIANCE_MODEL_SPECULATION=off")) "-Install -Cpu puts -Cpu in the service environment:`n$($r.Out)"
  # the job's last resort is the user's to set: the launcher passes it on and sets none itself
  foreach ($v in 'off', 'on', $null) {
    $r = Serve @($p1, '-Exe', $stub, '-Bus', '3', '-Ppc') @{ BRILLIANCE_PPC_LAST_RESORT = $v }
    Check ($r.Rc -eq 0 -and $r.Out -match "(?m)^resort=$v\s*$") "BRILLIANCE_PPC_LAST_RESORT=$v reaches radiance:`n$($r.Out)"
  }
  # process per card divides cards' pinned memory: on the CPU it is nothing, asked for or in the profile
  $split = Join-Path $tmp 'split.yaml'
  [IO.File]::WriteAllText($split, "server:`n  port: 18377`n  process-per-card: true`nmodels:`n  a:`n    model: $model`n")
  foreach ($a in @(@($p1, '-Ppc'), @(,$split))) {
    $r = Serve ($a + @('-Cpu', '-WhatIf', '-Exe', $Exe))
    Check ($r.Rc -eq 0 -and (Has $r.Out 'BRILLIANCE_PPC=0') -and (Has $r.Out '-Cpu serves in one process')) "-Cpu serves in one process:`n$($r.Out)"
  }
  # refusals
  $r = Serve @($p1, '-Cpu', '-Bus', '3', '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out 'takes neither -Bus nor -Device')) "-Cpu with -Bus:`n$($r.Out)"
  $r = Serve @($p1, '-WhatIf', '-Exe', $Exe, '-Env', 'BRILLIANCE_DEVICE=host')
  Check ($r.Rc -ne 0 -and (Has $r.Out '-Cpu, -Model, -Fetch and -ModelName set it')) "-Env BRILLIANCE_DEVICE is refused:`n$($r.Out)"

  # ======================================================================= -Model
  $two = Join-Path $tmp 'two.yaml'
  [IO.File]::WriteAllText($two, "server:`n  port: 18377`nmodels:`n  a:`n    model: $model`n  b:`n    model: $model`n    model-revision: main`n")
  $file = Join-Path $tmp 'my model.rad'
  [IO.File]::WriteAllText($file, 'x')
  $r = Serve @($p1, '-Model', $file, '-Bus', '3', '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "BRILLIANCE_MODEL_PATH=$file (from -Model") -and (Has $r.Out 'model a: model from environment (BRILLIANCE_MODEL_PATH)')) "-Model over the one model:`n$($r.Out)"
  $r = Serve @($p1, '-Model', $file, '-Bus', '3', '-Check', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "model a = $file, tp 1")) "-Check serves the file -Model names:`n$($r.Out)"
  $r = Serve @($two, '-Model', $file, '-Bus', '3', '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out 'models: names 2 (a, b); name it with BRILLIANCE_MODEL_NAME (launcher option -ModelName)')) "two models and no -ModelName:`n$($r.Out)"
  $r = Serve @($two, '-Model', $file, '-ModelName', 'b', '-Bus', '3', '-Check', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "model b = $file, tp 1") -and (Has $r.Out "model a = $model, tp 1")) "-ModelName b, its model-revision dropped:`n$($r.Out)"
  $r = Serve @($two, '-Model', $file, '-ModelName', 'c', '-Bus', '3', '-Check', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out 'BRILLIANCE_MODEL_NAME (c) is not a model under models: (a, b)')) "-ModelName of no model:`n$($r.Out)"
  $r = Serve @($p1, '-Model', (Join-Path $tmp 'not there.rad'), '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out 'no such file or folder')) "-Model of nothing:`n$($r.Out)"
  $r = Serve @($p1, '-ModelName', 'a', '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out '-ModelName says which model')) "-ModelName alone:`n$($r.Out)"
  $r = Serve @($p1, '-Fetch', '-WhatIf', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out "has no '# brilliance-fetch:")) "-Fetch on a profile that names nothing to fetch:`n$($r.Out)"

  # ======================================================================= -Background -Log NAME
  # A bare file name, against the caller's location. radiance (-Cpu: no card) fails on the missing
  # model and exits; the log has the launcher's lines, radiance's, and its exit status.
  # It is read while cmd still writes it: ReadAllText shares with no writer, and threw when a poll met one.
  function Read-GrowingLog([string]$path) {
    $fs = [IO.File]::Open($path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
    try { return (New-Object IO.StreamReader($fs)).ReadToEnd() } finally { $fs.Dispose() }
  }
  $work = Join-Path $tmp 'work dir'
  New-Item -ItemType Directory $work | Out-Null
  $bgProfile = Join-Path $tmp 'bg.yaml'
  [IO.File]::WriteAllText($bgProfile, "server:`n  host: 127.0.0.1`n  port: 18375`nmodels:`n  a:`n    model: $model`n")
  $r = Serve @($bgProfile, '-Background', '-Log', 'bare.log', '-Cpu', '-Exe', $Exe) @{} $work
  $compatLog = Join-Path $work 'compat.log'
  $captured = @(& $serve $bgProfile -Cpu -Exe $Exe -Background -Log $compatLog)
  Check ($LASTEXITCODE -eq 0 -and $captured.Count -eq 1 -and $captured[0] -match '^[1-9][0-9]*$') 'PowerShell background starts return only the PID'
  $until = (Get-Date).AddSeconds(60)
  while ((Get-Date) -lt $until -and (Test-Path -LiteralPath $compatLog) -and
         (Read-GrowingLog $compatLog) -notmatch 'radiance exit status') { Start-Sleep -Milliseconds 250 }
  $log = Join-Path $work 'bare.log'
  Check (-not (Has $r.Out 'Cannot bind argument') -and -not (Has $r.Out 'empty string')) "-Log NAME is accepted:`n$($r.Out)"
  $deadline = (Get-Date).AddSeconds(60); $text = ''
  while ((Get-Date) -lt $deadline) {
    if (Test-Path -LiteralPath $log) { $text = Read-GrowingLog $log; if ($text -match 'radiance exit status') { break } }
    Start-Sleep -Milliseconds 500
  }
  Check (Test-Path -LiteralPath $log) "the log is in the caller's folder ($log):`n$($r.Out)"
  Check (Has $r.Out "radiance startup report will be in $log") "-Background names the startup report's log:`n$($r.Out)"
  Check ((Has $text "--config $bgProfile") -and (Has $text 'serve: cards (-Cpu): HIP_VISIBLE_DEVICES=-1') -and
         (Has $text 'serve: environment BRILLIANCE_DEVICE=host (from -Cpu)')) "the log starts with the launcher's lines:`n$text"
  # Both builds report the runtime's host binding when -Cpu is used.
  $hostOnly = Has $text 'device: Brilliance Runtime (host)'
  Check ($hostOnly -and -not (Has $text 'device: Brilliance Runtime (brt-hip)') -and
         -not (Has $text 'built with HIP')) "radiance asks HIP for no device under -Cpu:`n$text"
  Check ($text -match 'radiance exit status [1-9]') "radiance ran, and its exit status is logged:`n$text"
  $r = Serve @($bgProfile, '-WhatIf', '-Background', '-Log', 'bare.log', '-Exe', $Exe) @{} $work
  Check (Has $r.Out "-Log `"$(Join-Path $work 'bare.log')`"") "-WhatIf shows the log's full path:`n$($r.Out)"
  # THE FIRST START (win\engine\settings.py): a -Background start writes its decision for the Desktop
  # app to the file BRILLIANCE_FIRST_START_STATE names, replacing (never reading) one already there, and
  # prints no note itself. A checkout has no MANIFEST.json, so it is never a first start.
  $stateDir = Join-Path $tmp 'first-start-run'
  New-Item -ItemType Directory $stateDir | Out-Null
  $stateFile = Join-Path $stateDir 'first-start.json'
  [IO.File]::WriteAllText($stateFile, '{"schema":1,"first_start":true,"copy":"x","marker":"y","quiet_s":1,"note":"stale"}')
  $r = Serve @($bgProfile, '-Background', '-Log', 'state.log', '-Cpu', '-Exe', $Exe) @{ BRILLIANCE_FIRST_START_STATE = $stateFile } $work
  $stateLog = Join-Path $work 'state.log'
  $deadline = (Get-Date).AddSeconds(60)
  while ((Get-Date) -lt $deadline) {
    if ((Test-Path -LiteralPath $stateLog) -and ((Read-GrowingLog $stateLog) -match 'radiance exit status')) { break }
    Start-Sleep -Milliseconds 500
  }
  $d = $null
  try { $d = ConvertFrom-Json ([IO.File]::ReadAllText($stateFile)) } catch { }
  Check ($d -and $d.schema -eq 1 -and $d.first_start -eq $false -and $d.quiet_s -eq 20 -and $d.note -like 'Windows Security is checking the new files.*' -and
         $d.marker -like '*\user\first-start.txt') "-Background writes the first-start decision over a stale one:`n$(if (Test-Path -LiteralPath $stateFile) { [IO.File]::ReadAllText($stateFile) })`n$($r.Out)"
  Check (-not (Has $r.Out 'Windows Security')) "-Background prints no first-start note:`n$($r.Out)"

  # ======================================================================= tools\reload-server.ps1
  # It names the file the server rereads, from the server's command line, and says when that is an
  # older serve.ps1's temporary copy. A cmd.exe stands in for radiance (it has no reload event: exit 2).
  # The stand-in must still be running when reload-server.ps1 reads its command line, which comes
  # after a powershell.exe start: it waits up to a minute (ping -n 61) and is ended (cmd and its
  # ping, stand-ins only) once the script has answered. Its 7 s before were not always enough beside
  # other work.
  $reload = (Resolve-Path (Join-Path $PSScriptRoot '..\tools\reload-server.ps1')).Path
  foreach ($c in @(@($p1, $false), @((Join-Path $env:TEMP 'brilliance-layout 1-4242.yaml'), $true))) {
    $fake = Start-Process -FilePath "$env:SystemRoot\System32\cmd.exe" -ArgumentList "/d /c ping -n 61 127.0.0.1 >nul & rem --config `"$($c[0])`"" -WindowStyle Hidden -PassThru
    $ErrorActionPreference = 'Continue'
    $o = (& powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $reload -ProcessId $fake.Id 2>&1 | ForEach-Object { "$_" }) -join "`n"
    $rc = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    Check ((Has $o "reload: process $($fake.Id) rereads $($c[0])") -and $rc -eq 2) "reload-server names the file it rereads:`n$o"
    Check (Has $o 'nothing was reloaded: process') "reload-server says that nothing was reloaded:`n$o"
    Check (Has $o 'use POST /admin/reload on its port') "reload-server names the other way to reload:`n$o"
    Check ((Has $o 'an older launcher made a temporary copy') -eq $c[1]) "reload-server flags a temporary copy only when it is one:`n$o"
    if (-not $fake.HasExited) {
      $ErrorActionPreference = 'Continue'
      & "$env:SystemRoot\System32\taskkill.exe" /T /F /PID $fake.Id 2>&1 | Out-Null
      $ErrorActionPreference = 'Stop'
    }
    $fake.WaitForExit(15000) | Out-Null
  }

  # ======================================================================= -Advise's default folder
  # Verify the actual default path without starting a planner or touching any cards.
  $reader = Join-Path $tmp 'advise-dir.py'
  [IO.File]::WriteAllText($reader, @'
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(sys.argv[1]).parents[1]))
from engine.serve import default_advise_dir
os.environ["LOCALAPPDATA"] = sys.argv[2]
print(default_advise_dir(Path(sys.argv[3])))
'@)
  $folder = & $python -I -B $reader $manager $tmp $p1
  $expected = Join-Path $tmp ('Brilliance\advise\' + [IO.Path]::GetFileNameWithoutExtension($p1))
  Check ($LASTEXITCODE -eq 0 -and $folder -eq $expected) "-Advise's default folder is $expected (got $folder)"
} finally {
  Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
Write-Host "serve_launcher_test: $($script:checks - $script:failed) of $($script:checks) checks hold"
if ($script:failed) { exit 1 }
exit 0
