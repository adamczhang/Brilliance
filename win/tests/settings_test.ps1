#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: user\settings.json and -Setup (engine/settings.py) -- -Setup -NoPrompt
  writing a valid file, -Setup answered in a console, -Setup -Show with each value's source, the
  precedence everywhere (a switch, then the environment, then settings.json, then the default) for
  the cards, the listener, the key and the model folder, a key file whose key is never printed or
  written, -Install taking the settings, the default profile and log folder, unknown keys kept, a
  newer schema read but not rewritten, a broken file refused, and the first-run line in a console
  only.
.DESCRIPTION
  ctest runs it (win\tests\CMakeLists.txt); no build, no card, no network:
    powershell -File win\tests\settings_test.ps1
  The package is a fixture: the checkout's Python management CLI, a radiance.cmd stub that
  answers --check with the listener it was given, and the card table BRILLIANCE_SERVE_TEST_DEVICES
  (the iGPU on bus 33, cards on buses 6, 3 and 9). BRILLIANCE_SERVE_TEST_NO_START stands in for a
  start. Writes under RAD_TEST_TMPDIR (else the system temp folder). Exit 0 when every check holds.
#>
$ErrorActionPreference = 'Stop'
if ([Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
  throw 'Run the settings fixture without elevation so its local update feed applies'
}
. (Join-Path $PSScriptRoot 'serve_fixture.ps1')
$script:failed = 0
$script:checks = 0
function Check([bool]$ok, [string]$what) {
  $script:checks++
  if (-not $ok) { $script:failed++; Write-Host "  FAIL $what" }
}
function Has([string]$text, [string]$part) { return $text.Contains($part) }
$utf8 = New-Object Text.UTF8Encoding($false)
function WriteText([string]$p, [string]$t) { [void][IO.Directory]::CreateDirectory((Split-Path -Parent $p)); [IO.File]::WriteAllText($p, $t, $utf8) }
function ReadJson([string]$p) { ConvertFrom-Json ([IO.File]::ReadAllText($p)) }

$base = $env:RAD_TEST_TMPDIR
if (-not $base) { $base = [IO.Path]::GetTempPath() }
$tmp = Join-Path $base ("brl-settings-test-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory $tmp | Out-Null
$names = 'BRILLIANCE_HF_CACHE', 'HIP_VISIBLE_DEVICES', 'BRILLIANCE_SERVE_TEST_DEVICES', 'BRILLIANCE_NO_UPDATE_CHECK', 'LOCALAPPDATA',
         'BRILLIANCE_SERVE_TEST_INTERACTIVE', 'BRILLIANCE_SERVE_TEST_NO_START', 'MY_TEST_KEY', 'XDG_CACHE_HOME', 'BRILLIANCE_UPDATE_API',
         'BRILLIANCE_FIRST_START', 'BRILLIANCE_FIRST_START_STATE'
$saved = @{}
foreach ($k in $names) { $saved[$k] = [Environment]::GetEnvironmentVariable($k) }
foreach ($k in $names) { [Environment]::SetEnvironmentVariable($k, $null) }
$env:BRILLIANCE_SERVE_TEST_DEVICES = '0:33:1,1:6:0,2:3:0,3:9:0'
# The notice reads an empty cache, and no start here reaches the check (which would find nothing).
$env:BRILLIANCE_UPDATE_API = 'http://127.0.0.1:9/none'
$env:LOCALAPPDATA = Join-Path $tmp 'localappdata'

# The package: what the launcher needs to reach a -WhatIf, and -Setup's suggestions.
$P = Join-Path $tmp 'pkg here'
WriteText "$P\profiles\alpha.yaml" "server:`n  host: 127.0.0.1`n  port: 8000`nmodels:`n  alpha:`n    model: C:/nonexistent/alpha.rad`n"
WriteText "$P\profiles\duo.yaml" "server:`n  host: 127.0.0.1`n  port: 8000`nmodels:`n  duo:`n    model: C:/nonexistent/duo.rad`n    tp: 2`n"
WriteText "$P\bin\radiance.cmd" (@'
@echo off
if "%BRILLIANCE_SERVER_API_KEY%"=="env:BRILLIANCE_SETTINGS_API_KEY" if not "%BRILLIANCE_SETTINGS_API_KEY%"=="secret-key-not-for-printing" exit /b 1
echo I radiance: server host %BRILLIANCE_SERVER_HOST% (stub), port %BRILLIANCE_SERVER_PORT% (stub), api key %BRILLIANCE_SERVER_API_KEY%
exit /b 0
'@ -replace '\r?\n', "`r`n")
WriteText "$P\bin\radiance.exe" 'stub'
WriteText "$P\share\radiance\kernels\k.txt" 'k'
WriteText "$P\MANIFEST.json" '{"brilliance":"0.4.2","source_commit":"abc","files":{}}'
WriteText "$P\libexec\brilliance\recommended.json" (@'
{"first_test": {"profile": "minicpm5-2b-1card", "download_gib": 3.04},
 "recommended": [{"family": "F", "profile": "flashnext-2card", "tp": 2, "download_gib": 113.32, "total_tok_s": 755},
                 {"family": "H", "profile": "hy4-2card-m300", "tp": 2, "download_gib": 120.89, "total_tok_s": 131},
                 {"family": "Q", "profile": "qwen4-35b-1card-df2", "tp": 1, "download_gib": 39.85, "total_tok_s": 1311}],
 "suggested": {"1": "qwen4-35b-1card-df2", "2": "flashnext-2card"}}
'@)
Install-ServeFixture $P
$python = "$P\runtime\python\python.exe"
$serve = "$P\engine\manage.py"
$exe = "$P\bin\radiance.cmd"
$sf = "$P\user\settings.json"

function Run([string[]]$a, [string]$in = $null) {
  $ErrorActionPreference = 'Continue'
  # A BOM in the redirected answers becomes part of the first drive name.
  $OutputEncoding = [Text.UTF8Encoding]::new($false)
  # Even a manual run has redirected input. Only the interactive test cases should ask.
  $o = "$in" | & $python -I -B $serve serve @a 2>&1 | ForEach-Object { "$_" }
  $rc = $LASTEXITCODE
  $ErrorActionPreference = 'Stop'
  return [pscustomobject]@{ Out = ($o -join "`n"); Rc = $rc }
}
function Start-WhatIf([string[]]$a) { Run (@($a) + @('-Exe', $exe, '-WhatIf')) }

try {
  # ============================================================== defaults, -Show
  $r = Run @('-Setup', '-Show')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'not written yet') -and (Has $r.Out "$env:LOCALAPPDATA\radiance\hf  (default)") -and (Has $r.Out 'every discrete card  (default)')) "-Show with no file gives the defaults:`n$($r.Out)"
  Check (-not (Test-Path $sf)) '-Show writes nothing'
  $r = Start-WhatIf @('alpha')
  Check ($r.Rc -eq 0 -and -not (Has $r.Out 'serve: settings:') -and (Has $r.Out 'HIP_VISIBLE_DEVICES=1,2,3')) "no settings: every discrete card, nothing named:`n$($r.Out)"
  $r = Run @()
  Check ($r.Rc -ne 0 -and (Has $r.Out 'name a profile')) "no profile and no default is refused:`n$($r.Out)"

  WriteText $sf '{"schema":1,"profile_default":"experimental/alpha"}'
  $r = Start-WhatIf @()
  Check ($r.Rc -eq 0 -and (Has $r.Out 'profile alpha (settings.json)')) "legacy default: $($r.Out)"
  WriteText $sf '{"schema":1,"profile_default":"experimental\\hy4-2card-m300-batch2048"}'
  $r = Run @('-Setup', '-Show')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'hy4-2card-m300-batch2048-legacy')) "legacy Hy4 default: $($r.Out)"
  WriteText $sf '{"schema":1,"profile_default":"experimental/../alpha"}'
  $r = Start-WhatIf @('alpha')
  Check ($r.Rc -ne 0 -and (Has $r.Out 'profile_default')) 'legacy default still rejects traversal'
  Remove-Item -LiteralPath $sf

  # ============================================================== -Setup -NoPrompt
  $md = Join-Path $tmp 'models dir'
  $r = Run @('-Setup', '-NoPrompt', '-ModelDir', $md, '-Bus', '3,9', '-Port', '8123', '-Listen', 'lan', '-ApiKey', 'env:MY_TEST_KEY', '-Channel', 'prerelease', '-UpdateCheck', 'off')
  Check ($r.Rc -eq 0 -and (Has $r.Out "wrote $sf")) "-Setup -NoPrompt writes the file:`n$($r.Out)"
  $raw = [IO.File]::ReadAllBytes($sf)
  Check (-not ($raw.Length -ge 3 -and $raw[0] -eq 0xEF -and $raw[1] -eq 0xBB -and $raw[2] -eq 0xBF)) 'settings.json has no byte-order mark'
  $j = ReadJson $sf
  Check ($j.schema -eq 1 -and $j.model_dir -eq $md -and $j.port -eq 8123 -and $j.listen -eq 'lan' -and $j.api_key -eq 'env:MY_TEST_KEY' -and
         $j.update_channel -eq 'prerelease' -and $j.update_check -eq $false) "settings.json holds the values:`n$([IO.File]::ReadAllText($sf))"
  Check ((@($j.cards.order) -join ',') -eq '3,9' -and (@($j.cards.'1') -join ',') -eq '3' -and (@($j.cards.'2') -join ',') -eq '3,9') "cards by count: $($j.cards | ConvertTo-Json -Compress)"
  Check ((Test-Path $md) -and (Has $r.Out 'writable')) 'the model folder is made and checked'
  Check ((Has $r.Out 'a quick first test: ".\Brilliance Server.cmd" minicpm5-2b-1card -Fetch (3.04 GiB to download)') -and
         (Has $r.Out 'recommended for 2 cards: ".\Brilliance Server.cmd" flashnext-2card -Fetch (113.32 GiB to download)') -and (Has $r.Out 'hy4-2card-m300 (120.89 GiB')) "the next commands:`n$($r.Out)"
  Check (-not (Has $r.Out 'listening on 0.0.0.0 with no API key')) 'a key is set, so no open-network note'
  $r = Run @('-Setup', '-NoPrompt', '-Bus', '5')
  Check ($r.Rc -ne 0 -and (Has $r.Out 'no discrete card on PCI bus 5')) "-Setup refuses a bus with no card:`n$($r.Out)"
  $r = Run @('-Setup', '-NoPrompt', '-Bus', '33')
  Check ($r.Rc -ne 0 -and (Has $r.Out 'no discrete card on PCI bus 33')) "-Setup refuses the integrated GPU:`n$($r.Out)"
  $before = [IO.File]::ReadAllText($sf)
  $r = Run @('-Setup', '-NoPrompt', '-ApiKey', 'sk-live-0123456789')
  Check ($r.Rc -ne 0 -and (Has $r.Out 'never written') -and [IO.File]::ReadAllText($sf) -eq $before -and -not ([IO.File]::ReadAllText($sf).Contains('sk-live'))) "a key itself is refused and not written:`n$($r.Out)"
  $r = Run @('-Setup', '-Bus', '3')
  Check ($r.Rc -ne 0 -and (Has $r.Out 'no console to ask in')) "-Setup with no console and no -NoPrompt says how:`n$($r.Out)"
  $r = Run @('-Setup', '-NoPrompt', '-Fetch')
  Check ($r.Rc -ne 0 -and (Has $r.Out '-Setup takes only')) "-Setup with a start option is refused:`n$($r.Out)"

  # ============================================================== -Show and the sources
  $r = Run @('-Setup', '-Show')
  Check ((Has $r.Out "$md  (settings.json)") -and (Has $r.Out '8123  (settings.json)') -and (Has $r.Out 'lan (0.0.0.0)  (settings.json)') -and (Has $r.Out 'off  (settings.json)') -and (Has $r.Out 'prerelease  (settings.json)')) "-Show names settings.json:`n$($r.Out)"
  $env:BRILLIANCE_HF_CACHE = Join-Path $tmp 'env models'
  $env:BRILLIANCE_NO_UPDATE_CHECK = '1'
  $env:HIP_VISIBLE_DEVICES = '3'
  $r = Run @('-Setup', '-Show')
  Check ((Has $r.Out "$env:BRILLIANCE_HF_CACHE  (BRILLIANCE_HF_CACHE)") -and (Has $r.Out 'off  (BRILLIANCE_NO_UPDATE_CHECK)') -and (Has $r.Out 'HIP_VISIBLE_DEVICES is set in this shell')) "-Show names the environment over the file:`n$($r.Out)"
  $env:HIP_VISIBLE_DEVICES = $null
  $env:BRILLIANCE_NO_UPDATE_CHECK = $null

  # ============================================================== precedence at a start
  $r = Start-WhatIf @('alpha')
  Check ((Has $r.Out 'HIP_VISIBLE_DEVICES=2') -and (Has $r.Out 'cards 3 for 1 card (settings.json)')) "settings.json's one-card bus:`n$($r.Out)"
  Check ((Has $r.Out 'BRILLIANCE_SERVER_PORT=8123') -and (Has $r.Out 'BRILLIANCE_SERVER_HOST=0.0.0.0') -and (Has $r.Out 'BRILLIANCE_SERVER_API_KEY=env:MY_TEST_KEY')) "settings.json's listener and key reach radiance:`n$($r.Out)"
  Check ((Has $r.Out "model folder $env:BRILLIANCE_HF_CACHE (BRILLIANCE_HF_CACHE)") -and -not (Has $r.Out "BRILLIANCE_HF_CACHE=$md")) "BRILLIANCE_HF_CACHE wins over model_dir:`n$($r.Out)"
  $env:BRILLIANCE_HF_CACHE = $null
  $r = Start-WhatIf @('duo')
  Check ((Has $r.Out 'HIP_VISIBLE_DEVICES=2,3') -and (Has $r.Out 'cards 3,9 for 2 cards (settings.json)') -and (Has $r.Out "BRILLIANCE_HF_CACHE=$md")) "a two-card profile takes settings.json's two, and model_dir reaches radiance:`n$($r.Out)"
  $r = Start-WhatIf @('duo', '-Bus', '6,9', '-Port', '9000', '-Listen', 'local', '-ApiKey', 'off')
  Check ((Has $r.Out 'HIP_VISIBLE_DEVICES=1,3') -and (Has $r.Out 'BRILLIANCE_SERVER_PORT=9000') -and (Has $r.Out 'BRILLIANCE_SERVER_HOST=127.0.0.1') -and (Has $r.Out 'BRILLIANCE_SERVER_API_KEY=off') -and
         -not (Has $r.Out 'port 8123') -and -not (Has $r.Out 'cards 3,9')) "switches win over settings.json:`n$($r.Out)"
  $env:HIP_VISIBLE_DEVICES = '3'
  $r = Start-WhatIf @('alpha')
  Check ((Has $r.Out 'HIP_VISIBLE_DEVICES=3') -and -not (Has $r.Out 'cards 3 for 1 card')) "HIP_VISIBLE_DEVICES wins over settings.json's cards:`n$($r.Out)"
  $env:HIP_VISIBLE_DEVICES = $null

  # Plain checks stay independent of inventory. Desktop Switch needs the cards a real launch would use.
  $switchArgs = @('alpha', '-Check', '-SwitchCheck', '-Exe', $exe, '-NoPrompt', '-ApiKey', 'off')
  $inventory = $env:BRILLIANCE_SERVE_TEST_DEVICES
  try {
    $env:BRILLIANCE_SERVE_TEST_DEVICES = '0:33:1,1:6:0'
    $r = Run @('alpha', '-Check', '-Exe', $exe, '-ApiKey', 'off')
    Check ($r.Rc -eq 0) "plain check ignores stale saved cards $($r.Out)"
    $r = Run $switchArgs
    Check ($r.Rc -ne 0 -and (Has $r.Out 'no HIP device on PCI bus 3')) "stale saved bus refused $($r.Out)"
    $r = Run ($switchArgs + @('-Bus', '6'))
    Check ($r.Rc -eq 0 -and (Has $r.Out 'brilliance-switch-check: v1')) "explicit bus overrides stale saved bus $($r.Out)"
    WriteText "$P\profiles\missing.yaml" "models:`n  alpha:`n    model: C:/nonexistent/alpha.rad`n    draft-model: C:/nonexistent/draft.rad`n"
    $missing = @('missing', '-Check', '-SwitchCheck', '-Exe', $exe, '-NoPrompt', '-ApiKey', 'off', '-Bus', '6')
    $r = Run $missing
    Check ($r.Rc -eq 4 -and -not (Has $r.Out 'brilliance-switch-check: v1')) "missing switch companion returns a distinct status $($r.Out)"
    $r = Run ($missing + @('-Draft', 'off'))
    Check ($r.Rc -eq 0 -and (Has $r.Out 'brilliance-switch-check: v1')) "intentional draft override permits switching $($r.Out)"
    $env:HIP_VISIBLE_DEVICES = '1'
    $r = Run $switchArgs
    Check ($r.Rc -eq 0) "caller mask wins over saved cards $($r.Out)"
    $r = Run @('duo', '-Check', '-SwitchCheck', '-Exe', $exe, '-ApiKey', 'off')
    Check ($r.Rc -ne 0 -and (Has $r.Out 'Switch needs 2')) "mask too small for duo $($r.Out)"
    $env:HIP_VISIBLE_DEVICES = $null
    foreach ($bus in '255', '33', '6,6') {
      $r = Run ($switchArgs + @('-Bus', $bus))
      Check ($r.Rc -ne 0) "invalid explicit switch bus $bus refused $($r.Out)"
    }
    $env:BRILLIANCE_SERVE_TEST_DEVICES = '0:3:0,1:3:0'
    $r = Run $switchArgs
    Check ($r.Rc -ne 0 -and (Has $r.Out 'unique discrete')) "ambiguous saved bus refused $($r.Out)"
    $env:BRILLIANCE_SERVE_TEST_DEVICES = 'none'
    $r = Run $switchArgs
    Check ($r.Rc -ne 0) "unavailable HIP inventory refused $($r.Out)"
    $env:BRILLIANCE_SERVE_TEST_DEVICES = '0:3:-1'
    $r = Run $switchArgs
    Check ($r.Rc -ne 0) "unknown device type refused $($r.Out)"
    $env:BRILLIANCE_SERVE_TEST_DEVICES = $inventory
    $savedSettings = [IO.File]::ReadAllText($sf)
    try {
      WriteText $sf '{"cards":{"1":[0]}}'
      $r = Run $switchArgs
      Check ($r.Rc -ne 0 -and (Has $r.Out 'no HIP device on PCI bus 0')) "saved bus zero checked $($r.Out)"
    } finally { WriteText $sf $savedSettings }
  } finally {
    $env:BRILLIANCE_SERVE_TEST_DEVICES = $inventory
    $env:HIP_VISIBLE_DEVICES = $null
  }

  # Replace only the process creation in this disposable copy. No server can start.
  $env:BRILLIANCE_FIRST_START_STATE = Join-Path $tmp 'first-start.json'
  $env:BRILLIANCE_FIRST_START = 'stale'
  [IO.File]::AppendAllText("$P\engine\processes.py", @'


def background(exe, config, log, env, append=True):
    if exe.name != "radiance.cmd":
        raise RuntimeError("Background did not use the selected executable")
    if env.get("BRILLIANCE_FIRST_START") != "1":
        raise RuntimeError("Desktop first-start flag missing")
    return 4242
'@, $utf8)
  $localFile = Join-Path $tmp 'local choice.rad'
  $launchLog = Join-Path $tmp 'server.log'
  WriteText $localFile 'fixture'
  $r = Run @('alpha', '-Model', $localFile, '-Exe', $exe, '-Background', '-Log', $launchLog,
             '-NoPrompt', '-ApiKey', 'off', '-DesktopGeneration', '7')
  $decision = $null
  if (Test-Path $env:BRILLIANCE_FIRST_START_STATE) { $decision = ReadJson $env:BRILLIANCE_FIRST_START_STATE }
  Check ($decision.first_start -eq $true -and $decision.copy -eq '0.4.2+abc') "Desktop first-start decision $($r.Out)"
  $env:BRILLIANCE_FIRST_START_STATE = $null
  $env:BRILLIANCE_FIRST_START = $null
  $identity = $null
  if (Test-Path -LiteralPath "$launchLog.identity.json") { $identity = ReadJson "$launchLog.identity.json" }
  Check ($r.Rc -eq 0 -and $r.Out -match '(?m)^4242\s*$' -and $identity.pid -eq 4242 -and
         $identity.generation -eq 7 -and $identity.model_path -eq $localFile -and $identity.plugin -eq 'auto' -and $identity.provider -eq 'radiance') "Desktop PID and identity $($r.Out)"

  # ============================================================== -Install takes them
  $env:MY_TEST_KEY = 'test-key-value'   # -Install copies env:NAME's value into the service's key file
  $r = Run @('alpha', '-Exe', $exe, '-Install', '-WhatIf', '-Name', 'Brilliance-settings-test-none')
  $entries = @($r.Out -split "`n" | Where-Object { $_ -match 'Set registry Environment \(REG_MULTI_SZ\)' } | ForEach-Object { ($_ -replace '^.*REG_MULTI_SZ\) for [^:]+: ', '') -split ', ' })
  Check ((Has $r.Out 'the service takes these') -and ($entries -contains 'HIP_VISIBLE_DEVICES=2') -and ($entries -contains 'BRILLIANCE_SERVER_PORT=8123') -and ($entries -contains "BRILLIANCE_HF_CACHE=$md")) "-Install -WhatIf puts the settings in the service's environment:`n$($r.Out)"

  # ============================================================== a key file
  $kf = Join-Path $tmp 'key.txt'
  WriteText $kf "secret-key-not-for-printing`r`n"
  $j = ReadJson $sf; $j.api_key = "file:$kf"; WriteText $sf ($j | ConvertTo-Json -Depth 5)
  $r = Start-WhatIf @('alpha')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'BRILLIANCE_SERVER_API_KEY=env:BRILLIANCE_SETTINGS_API_KEY') -and
         (Has $r.Out 'API key env:BRILLIANCE_SETTINGS_API_KEY') -and -not (Has $r.Out 'secret-key-not')) "a key file: radiance gets the key in a variable, never printed:`n$($r.Out)"
  $r = Run @('alpha', '-Exe', $exe, '-Install', '-WhatIf', '-Name', 'Brilliance-settings-test-none')
  Check ((Has $r.Out '--env-from-file') -and -not (Has $r.Out 'secret-key-not')) "-Install with a key file: a key file for the service, the key not shown:`n$($r.Out)"
  Check (-not ([IO.File]::ReadAllText($sf).Contains('secret-key'))) 'settings.json holds the path, not the key'

  # ============================================================== the default profile, the log folder
  $logs = Join-Path $tmp 'logs'
  $r = Run @('alpha', '-Setup', '-NoPrompt', '-LogDir', $logs)
  $j = ReadJson $sf
  Check ($r.Rc -eq 0 -and $j.profile_default -eq 'alpha' -and $j.log_dir -eq $logs -and $j.port -eq 8123 -and $j.api_key -eq "file:$kf") "a re-run keeps the other values and adds these:`n$($r.Out)"
  $r = Start-WhatIf @()
  Check ((Has $r.Out 'profile alpha (settings.json)') -and (Has $r.Out 'alpha.yaml')) "no profile named: settings.json's default:`n$($r.Out)"
  $r = Start-WhatIf @('-Background')
  Check (Has $r.Out "$logs\radiance-alpha.log") "-Background's default log goes in log_dir:`n$($r.Out)"

  # ============================================================== unknown keys, a newer schema, a broken file
  $j = ReadJson $sf; $j | Add-Member -NotePropertyName colour -NotePropertyValue 'blue'; WriteText $sf ($j | ConvertTo-Json -Depth 5)
  $r = Start-WhatIf @('alpha')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'colour is not a setting this version knows')) "an unknown key is noted and the start goes on:`n$($r.Out)"
  $r = Run @('-Setup', '-NoPrompt', '-Port', '8124')
  $j = ReadJson $sf
  Check ($r.Rc -eq 0 -and $j.colour -eq 'blue' -and $j.port -eq 8124) '-Setup keeps an unknown key'
  WriteText $sf '{"schema": 2, "port": 8125, "listen": "local", "future_thing": {"x": 1}}'
  $r = Start-WhatIf @('alpha')
  Check ($r.Rc -eq 0 -and (Has $r.Out 'written by a newer Brilliance') -and (Has $r.Out 'BRILLIANCE_SERVER_PORT=8125')) "a newer schema: the known keys apply:`n$($r.Out)"
  $before = [IO.File]::ReadAllText($sf)
  $r = Run @('-Setup', '-NoPrompt', '-Port', '8126')
  Check ($r.Rc -ne 0 -and (Has $r.Out 'does not rewrite it') -and [IO.File]::ReadAllText($sf) -eq $before) "-Setup does not rewrite a newer file:`n$($r.Out)"
  WriteText $sf '{"port": 8125,'
  $r = Start-WhatIf @('alpha')
  Check ($r.Rc -ne 0 -and (Has $r.Out 'settings.json is not valid JSON')) "a broken file is refused by name:`n$($r.Out)"
  WriteText $sf '{"api_key": "sk-in-the-file"}'
  $r = Start-WhatIf @('alpha')
  Check ($r.Rc -ne 0 -and (Has $r.Out 'never the key itself')) "a key written into settings.json is refused:`n$($r.Out)"
  WriteText $sf '{"cards": {"2": [3]}}'
  $r = Start-WhatIf @('alpha')
  # Windows PowerShell 5.1 can wrap the error at a space when the package is on a mapped drive.
  $message = $r.Out -replace '[ \t]*\r?\n[ \t]*', ' '
  Check ($r.Rc -ne 0 -and (Has $message 'cards.2 names 1 bus(es); it takes 2')) "a wrong card count is refused:`n$($r.Out)"

  # ============================================================== -Setup in a console
  Remove-Item $sf
  $env:BRILLIANCE_SERVE_TEST_INTERACTIVE = '1'
  $md2 = Join-Path $tmp 'asked models'
  $answers = @($md2, '9,3', '', 'local', 'off', '', 'on', 'y', 'n') -join "`n"
  $r = Run @('-Setup') ($answers + "`n")
  $j = $(if (Test-Path $sf) { ReadJson $sf } else { $null })
  Check ($r.Rc -eq 0 -and $j -and $j.model_dir -eq $md2 -and (@($j.cards.order) -join ',') -eq '9,3' -and $j.port -eq 8000 -and $j.listen -eq 'local' -and
         $j.api_key -eq 'off' -and $j.update_channel -eq 'stable' -and $j.update_check -eq $true) "-Setup in a console writes the answers:`n$($r.Out)"
  Check ((Has $r.Out 'PCI bus 6') -and (Has $r.Out 'PCI bus 33') -and (Has $r.Out '(integrated)')) "-Setup lists the cards:`n$($r.Out)"
  Check ((Has $r.Out 'x4 link') -and -not (Has $r.Out 'bus 32')) 'the riser advice is general'
  Check ([Environment]::GetEnvironmentVariable('BRILLIANCE_HF_CACHE', 'User') -ne $md2) 'the account''s environment is untouched'
  $r = Run @('-Setup') ("`n`n`n`n`n`n`nn`n")
  Check ($r.Rc -eq 1 -and (Has $r.Out 'nothing was written') -and (ReadJson $sf).model_dir -eq $md2) "a re-run offers the current values and a no writes nothing:`n$($r.Out)"
  $r = Run @('-Setup') ("$md2`n")
  Check ($r.Rc -ne 0 -and (Has $r.Out 'the input ended') -and (ReadJson $sf).model_dir -eq $md2) "input that ends early writes nothing:`n$($r.Out)"

  # ============================================================== the first run
  Remove-Item $sf
  $env:BRILLIANCE_SERVE_TEST_NO_START = '1'
  $r = Run @('alpha', '-Exe', $exe) "`n"
  Check ((Has $r.Out 'Run ".\Brilliance Server.cmd" -Setup to save your model folder and cards. Press Enter to continue with defaults') -and (Test-Path $sf) -and
         (ReadJson $sf).schema -eq 1) "a first start in a console offers -Setup, and Enter goes on:`n$($r.Out)"
  $r = Run @('alpha', '-Exe', $exe) "`n"
  Check (-not (Has $r.Out 'Run ".\Brilliance Server.cmd" -Setup')) "it is not asked again:`n$($r.Out)"
  Remove-Item $sf
  $r = Run @('alpha', '-Exe', $exe, '-Background') "`n"
  Check (-not (Has $r.Out 'Run ".\Brilliance Server.cmd" -Setup') -and -not (Test-Path $sf)) "-Background is never asked:`n$($r.Out)"
  $env:BRILLIANCE_SERVE_TEST_INTERACTIVE = $null
  $r = Run @('alpha', '-Exe', $exe)
  Check (-not (Has $r.Out 'Run ".\Brilliance Server.cmd" -Setup') -and -not (Test-Path $sf)) "no console: never asked:`n$($r.Out)"
  $env:BRILLIANCE_SERVE_TEST_INTERACTIVE = '1'
  $r = Run @('alpha', '-Exe', $exe, '-Install', '-WhatIf', '-Name', 'Brilliance-settings-test-none') "`n"
  Check (-not (Has $r.Out 'Run ".\Brilliance Server.cmd" -Setup')) "-Install is never asked:`n$($r.Out)"
  $env:BRILLIANCE_SERVE_TEST_INTERACTIVE = $null
  $env:BRILLIANCE_SERVE_TEST_NO_START = $null
} finally {
  foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
  if ($script:failed -eq 0) { Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue }
  else { Write-Host "  (kept $tmp)" }
}
if ($script:failed) { Write-Host "settings_test: $($script:failed) of $($script:checks) checks failed"; exit 1 }
Write-Host "settings_test: all $($script:checks) checks passed"
exit 0
