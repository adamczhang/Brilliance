#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: user\settings.json -- read for every serve.ps1 start, written by serve.ps1 -Setup.
  serve.ps1 dot-sources this file; it is not run by itself.

.DESCRIPTION
  THE FILE. user\settings.json (UTF-8, no byte-order mark) beside versions\ in an install -Update
  manages, else beside serve.ps1 (an unzipped package; Scoop keeps it across updates). Every key is
  optional:
      schema            1
      model_dir         where -Fetch stores models and radiance fetches a repo-id model
                        (BRILLIANCE_HF_CACHE for radiance)
      cards             PCI buses by card count: {"order": [3, 9], "1": [3], "2": [3, 9]}; a profile
                        that needs N cards takes "N", else the first N of "order"
      port              the listening port
      listen            local (127.0.0.1), lan (0.0.0.0), or an address
      api_key           off, env:NAME (the key is in that environment variable) or file:PATH (a file
                        holding only the key); never the key itself
      update_channel    stable or prerelease (serve.ps1 -Update and the notice)
      update_check      true or false: the launch notice's once-a-day check
      profile_default   the profile serve.ps1 starts when none is named
      log_dir           where -Background writes its default log
  Unknown keys are kept and left alone. A file written by a newer Brilliance (a higher schema) is
  read for the keys this version knows, and -Setup does not rewrite it.

  PRECEDENCE, everywhere: a switch on the command line, then the environment, then settings.json,
  then the built-in default. The environment layer is BRILLIANCE_HF_CACHE for the model folder,
  HIP_VISIBLE_DEVICES for the cards and BRILLIANCE_NO_UPDATE_CHECK=1 for the check. The listener and
  the key have none: serve.ps1 ignores BRILLIANCE_SERVER_* left in a shell, so a stray value never
  opens a server to the network. Below settings.json the profile's own server: block applies.

  Windows PowerShell 5.1 compatible; ASCII only.
#>

# THIS PROCESS'S ENVIRONMENT, set with $null or '' meaning "remove it", as Windows PowerShell 5.1 has
# always done (discussion #21). PowerShell hands $null to a .NET string parameter as '', and from
# PowerShell 7.5 (.NET 9) [Environment]::SetEnvironmentVariable(name, '') keeps the name with an empty
# value: HIP_VISIBLE_DEVICES= reached radiance and HIP showed it no card. [NullString]::Value is the
# null .NET needs to remove it, in 5.1 and 7 alike.
function Set-BrlProcessEnv([string]$Name, $Value) {
  if ($null -eq $Value -or "$Value" -eq '') { [Environment]::SetEnvironmentVariable($Name, [NullString]::Value, 'Process') }
  else { [Environment]::SetEnvironmentVariable($Name, [string]$Value, 'Process') }
}

$BrlSettingsSchema = 1
$BrlSettingsKeys = @('schema', 'model_dir', 'cards', 'port', 'listen', 'api_key', 'update_channel', 'update_check', 'profile_default', 'log_dir')

# ============================================================================== reading
function Test-BrlInt($v) { return ($v -is [int] -or $v -is [long] -or (($v -is [double] -or $v -is [decimal]) -and [Math]::Floor($v) -eq $v)) }
function Test-BrlBusList($v) {
  $a = @($v)
  if (-not $a.Count) { return $false }
  foreach ($x in $a) { if (-not (Test-BrlInt $x) -or $x -lt 0 -or $x -gt 255) { return $false } }
  return (@($a | Select-Object -Unique).Count -eq $a.Count)
}
function Test-BrlApiKey([string]$v) {
  return ($v -eq 'off' -or $v -match '^env:[A-Za-z_][A-Za-z0-9_]*$' -or $v -match '^file:.+')
}
function Test-BrlListen([string]$v) {
  if ($v -in 'local', 'lan', 'localhost') { return $true }
  $ip = $null
  return [Net.IPAddress]::TryParse($v, [ref]$ip)
}
function ConvertTo-BrlListen([string]$v) {
  switch ($v) { 'local' { return '127.0.0.1' } 'lan' { return '0.0.0.0' } default { return $v } }
}
function Assert-BrlSettingValues($d, [string]$path) {
  $has = { param($k) [bool]($d.PSObject.Properties[$k] -and $null -ne $d.$k) }
  $bad = { param($k, $what) throw "${path}: ${k} is $(ConvertTo-Json $d.$k -Compress -Depth 4); it takes $what. Fix it, or run serve.ps1 -Setup" }
  foreach ($k in 'model_dir', 'listen', 'api_key', 'update_channel', 'profile_default', 'log_dir') {
    if ((& $has $k) -and ($d.$k -isnot [string] -or -not $d.$k)) { & $bad $k 'a string' }
  }
  if ((& $has 'port') -and (-not (Test-BrlInt $d.port) -or $d.port -lt 1 -or $d.port -gt 65535)) { & $bad 'port' 'a port number from 1 to 65535' }
  if ((& $has 'listen') -and -not (Test-BrlListen $d.listen)) { & $bad 'listen' 'local, lan or an IP address' }
  if ((& $has 'api_key') -and -not (Test-BrlApiKey $d.api_key)) {
    throw "${path}: api_key takes off, env:NAME or file:PATH, never the key itself. Move the key into an environment variable or a file only you can read, and name that here"
  }
  if ((& $has 'update_channel') -and $d.update_channel -notin 'stable', 'prerelease') { & $bad 'update_channel' 'stable or prerelease' }
  if ((& $has 'update_check') -and $d.update_check -isnot [bool]) { & $bad 'update_check' 'true or false' }
  if ((& $has 'profile_default') -and $d.profile_default -match '^experimental[\\/]([a-z0-9][a-z0-9._-]*)$') {
    $d.profile_default = $Matches[1]
    if ($d.profile_default -eq 'hy4-2card-m300-batch2048') { $d.profile_default += '-legacy' }
  }
  if ((& $has 'profile_default') -and $d.profile_default -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]*$') { & $bad 'profile_default' "a profile's name" }
  if (& $has 'cards') {
    if ($d.cards -isnot [Management.Automation.PSCustomObject]) { & $bad 'cards' '{"order": [buses], "1": [bus], "2": [bus, bus], ...}' }
    foreach ($p in $d.cards.PSObject.Properties) {
      if ($p.Name -notmatch '^(order|[1-9]\d?)$' -or -not (Test-BrlBusList $p.Value)) { & $bad 'cards' '{"order": [buses], "1": [bus], "2": [bus, bus], ...}: PCI bus numbers, each once' }
      if ($p.Name -ne 'order' -and @($p.Value).Count -ne [int]$p.Name) { throw "${path}: cards.$($p.Name) names $(@($p.Value).Count) bus(es); it takes $($p.Name)" }
    }
  }
}
# The file as it is: Data (null when there is none), Notes to print, Newer (a higher schema).
function Read-BrlSettings([string]$path) {
  $r = [pscustomobject]@{ Path = $path; Exists = $false; Data = $null; Notes = @(); Newer = $false }
  if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { return $r }
  $r.Exists = $true
  $d = $null
  try { $d = ConvertFrom-Json ([IO.File]::ReadAllText($path, [Text.Encoding]::UTF8)) }
  catch { throw "$path is not valid JSON ($((("$($_.Exception.Message)") -split "`n")[0])). Fix it, or remove it and run serve.ps1 -Setup" }
  if ($d -isnot [Management.Automation.PSCustomObject]) { throw "$path holds no settings object ({...}). Fix it, or remove it and run serve.ps1 -Setup" }
  $schema = 1
  if ($d.PSObject.Properties['schema'] -and $null -ne $d.schema) {
    if (-not (Test-BrlInt $d.schema) -or $d.schema -lt 1) { throw "${path}: schema is $($d.schema); it takes a whole number from 1" }
    $schema = [int]$d.schema
  }
  if ($schema -gt $BrlSettingsSchema) {
    $r.Newer = $true
    $r.Notes += "$path was written by a newer Brilliance (schema $schema); this version uses the settings it knows"
  }
  $unknown = @($d.PSObject.Properties.Name | Where-Object { $BrlSettingsKeys -notcontains $_ })
  if ($unknown.Count) { $r.Notes += "${path}: $($unknown -join ', ') $(if ($unknown.Count -eq 1) { 'is not a setting' } else { 'are not settings' }) this version knows; left as $(if ($unknown.Count -eq 1) { 'it is' } else { 'they are' })" }
  Assert-BrlSettingValues $d $path
  $r.Data = $d
  return $r
}
function Get-BrlSetting($s, [string]$k) {
  if ($s -and $s.Data -and $s.Data.PSObject.Properties[$k] -and $null -ne $s.Data.$k) { return $s.Data.$k }
  return $null
}
# The buses settings.json gives a profile that needs $n cards, or $null.
function Get-BrlCardsFor($s, [int]$n) {
  $c = Get-BrlSetting $s 'cards'
  if (-not $c) { return $null }
  if ($c.PSObject.Properties["$n"]) { return , @(@($c."$n") | ForEach-Object { [int]$_ }) }
  if ($c.PSObject.Properties['order']) {
    $o = @($c.order)
    if ($o.Count -ge $n) { return , @($o[0..($n - 1)] | ForEach-Object { [int]$_ }) }
  }
  return $null
}
function Format-BrlCards($c) {
  if (-not $c) { return '' }
  $parts = @()
  foreach ($p in $c.PSObject.Properties) { $parts += "$($p.Name): $((@($p.Value)) -join ',')" }
  return ($parts -join '; ')
}
# A key file's key: its one line, without a byte-order mark or line end.
function Read-BrlKeyFile([string]$path) {
  if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "api_key file:${path}: there is no such file" }
  $t = [IO.File]::ReadAllText($path, [Text.Encoding]::UTF8).TrimStart([char]0xFEFF).TrimEnd("`r", "`n")
  if (-not $t) { throw "api_key file:${path}: the file is empty" }
  if ($t -match "[`r`n]") { throw "api_key file:${path}: the file holds more than one line; it holds only the key" }
  return $t
}

# ============================================================================== precedence
# Each setting's value and where it came from: the switch, the environment, settings.json, or the
# default. $sw holds the switches as given (empty when not).
function Get-BrlEffective($s, [hashtable]$sw = @{}) {
  $e = [ordered]@{}
  $add = { param($k, $v, $src) $e[$k] = [pscustomobject]@{ Value = $v; Source = $src } }
  $md = Get-BrlSetting $s 'model_dir'
  if ($sw['ModelDir']) { & $add 'model_dir' $sw['ModelDir'] '-ModelDir' }
  elseif ($env:BRILLIANCE_HF_CACHE) { & $add 'model_dir' $env:BRILLIANCE_HF_CACHE 'BRILLIANCE_HF_CACHE' }
  elseif ($md) { & $add 'model_dir' $md 'settings.json' }
  elseif ($env:LOCALAPPDATA) { & $add 'model_dir' (Join-Path $env:LOCALAPPDATA 'radiance\hf') 'default' }
  else { & $add 'model_dir' $null 'default' }
  foreach ($k in @(@('port', 'Port'), @('listen', 'Listen'), @('api_key', 'ApiKey'))) {
    $v = Get-BrlSetting $s $k[0]
    if ($sw[$k[1]]) { & $add $k[0] $sw[$k[1]] "-$($k[1])" }
    elseif ($null -ne $v) { & $add $k[0] $v 'settings.json' }
    else { & $add $k[0] $null 'the profile' }
  }
  $ch = Get-BrlSetting $s 'update_channel'
  & $add 'update_channel' $(if ($ch) { $ch } else { 'stable' }) $(if ($ch) { 'settings.json' } else { 'default' })
  $uc = Get-BrlSetting $s 'update_check'
  if ($env:BRILLIANCE_NO_UPDATE_CHECK -eq '1') { & $add 'update_check' $false 'BRILLIANCE_NO_UPDATE_CHECK' }
  elseif ($null -ne $uc) { & $add 'update_check' ([bool]$uc) 'settings.json' }
  else { & $add 'update_check' $true 'default' }
  $pd = Get-BrlSetting $s 'profile_default'
  & $add 'profile_default' $pd $(if ($pd) { 'settings.json' } else { 'default' })
  $ld = Get-BrlSetting $s 'log_dir'
  & $add 'log_dir' $ld $(if ($ld) { 'settings.json' } else { 'default' })
  $cards = Get-BrlSetting $s 'cards'
  if ($env:HIP_VISIBLE_DEVICES) { & $add 'cards' "HIP_VISIBLE_DEVICES=$env:HIP_VISIBLE_DEVICES" 'HIP_VISIBLE_DEVICES' }
  elseif ($cards) { & $add 'cards' (Format-BrlCards $cards) 'settings.json' }
  else { & $add 'cards' 'every discrete card' 'default' }
  return $e
}

# ============================================================================== writing
function Write-BrlSettings([string]$path, $data) {
  [void][IO.Directory]::CreateDirectory((Split-Path -Parent $path))
  $tmp = "$path.tmp-$PID"
  [IO.File]::WriteAllText($tmp, (($data | ConvertTo-Json -Depth 6) + "`n"), (New-Object Text.UTF8Encoding($false)))
  if (Test-Path -LiteralPath $path -PathType Leaf) {
    $old = ConvertFrom-Json ([IO.File]::ReadAllText($path))
    $backup = "$path.schema-0.bak"
    if (-not $old.PSObject.Properties['schema'] -and -not (Test-Path -LiteralPath $backup)) {
      [IO.File]::Replace($tmp, $path, $backup)
    } else {
      [IO.File]::Replace($tmp, $path, [NullString]::Value)
    }
  } else {
    [IO.File]::Move($tmp, $path)
  }
}

# ============================================================================== the first start
# The first start of an unpacked copy: Windows Security checks each new DLL the first time the engine
# loads it (with cloud-delivered protection on, the default, it holds the load until the cloud check
# answers), so that start can show nothing new for two or three minutes on a busy machine; later
# starts take seconds. user\first-start.txt names the last copy whose start reached ready: MANIFEST.json's
# brilliance version and source commit, and its variant. A copy it does not name is on its first start;
# a checkout (no MANIFEST.json) never is, and neither is a copy whose marker cannot be read.
#   - serve.ps1 in the foreground, its output on a console a person reads, says $BrlFirstStartNote once
#     when that start has shown nothing new for $BrlFirstStartQuietS seconds, and writes the marker
#     when the server listens (Step-BrlFirstStartWatch decides both from the console's last lines).
#   - serve.ps1 -Background writes this decision to the file BRILLIANCE_FIRST_START_STATE names, for the
#     Desktop app (dashboard.py: first_start_state), which shows the same note in "Starting the model"
#     after the same silence of its engine log and writes the marker when its model is ready.
# Neither a log, a redirected output, -Check, -WhatIf, -Advise nor a service ever gets the note. Nothing
# here changes a time limit, the stall watch, or what Windows checks.
#   - Those two starts (Get-BrlFirstStartEnv) also run radiance with BRILLIANCE_FIRST_START=1, so the
#     engine's own report after 120 s of startup silence (core\util\stallwatch.cpp) says that Windows
#     Security is still checking the new files instead of asking for a report. Every other start runs
#     radiance without it and gets that report word for word as before.
$BrlFirstStartQuietS = 20
$BrlFirstStartNote = 'Windows Security is checking the new files. This happens once after unpacking and can take a few minutes.'
function Get-BrlCopyId([string]$packageDir) {
  $m = Join-Path $packageDir 'MANIFEST.json'
  if (-not (Test-Path -LiteralPath $m -PathType Leaf)) { return '' }
  try { $d = ConvertFrom-Json ([IO.File]::ReadAllText($m, [Text.Encoding]::UTF8)) } catch { return '' }
  if ($d -isnot [Management.Automation.PSCustomObject]) { return '' }
  $v = $d.brilliance
  $c = $d.source_commit
  if ($v -isnot [string] -or -not $v -or $c -isnot [string] -or -not $c) { return '' }
  $id = "$v+$c"
  if ($d.PSObject.Properties['variant'] -and $d.variant -is [string] -and $d.variant) { $id += " $($d.variant)" }
  return $id
}
# First (a first start of this copy), Copy (its identity, '' for none) and Marker (user\first-start.txt).
function Get-BrlFirstStart([string]$packageDir, [string]$userDir) {
  $r = [pscustomobject]@{ First = $false; Copy = (Get-BrlCopyId $packageDir); Marker = (Join-Path $userDir 'first-start.txt') }
  if (-not $r.Copy) { return $r }
  $done = ''
  try {
    if (Test-Path -LiteralPath $r.Marker -PathType Leaf) { $done = ([IO.File]::ReadAllText($r.Marker, [Text.Encoding]::UTF8)).Trim() }
  } catch { return $r }
  $r.First = ($done -ne $r.Copy)
  return $r
}
# After the first start reached ready: the marker names this copy. Never throws; $true when written.
function Write-BrlFirstStartDone($fs) {
  if (-not $fs -or -not $fs.First -or -not $fs.Copy) { return $false }
  try {
    [void][IO.Directory]::CreateDirectory((Split-Path -Parent $fs.Marker))
    [IO.File]::WriteAllText($fs.Marker, "$($fs.Copy)`n", (New-Object Text.UTF8Encoding($false)))
    return $true
  } catch { return $false }
}
# Whether a start watches its console for the note: a first start in the foreground whose output is on
# a console a person reads, not a file, a pipe or another host.
function Test-BrlFirstStartWatch([bool]$first, [bool]$foreground, [string]$hostName, [bool]$redirected) {
  return ($first -and $foreground -and $hostName -eq 'ConsoleHost' -and -not $redirected)
}
# The watch over one start. $launch is the launcher's last line before radiance runs: only a listening
# line after it (or, once it has scrolled away, anywhere) is this start's, so an earlier server's
# "listening" still on the screen is never taken for this one. When the first look cannot find it, the
# start is never taken for ready (and the marker is not written) but the note can still be said.
function New-BrlFirstStartWatch([double]$quietS, [string]$launch) {
  return [pscustomobject]@{ QuietS = $quietS; Launch = $launch; Anchored = $false; Last = $null; Since = 0.0; Said = $false; Done = $false }
}
# One look at the console's last lines ($screen) at $now seconds: 'say' (the note, once), 'ready' (the
# server listens: write the marker; the watch is over), or ''.
function Step-BrlFirstStartWatch($w, [string]$screen, [double]$now) {
  if ($w.Done) { return '' }
  if ($null -eq $w.Last) { $w.Anchored = [bool]($w.Launch -and $screen.Contains($w.Launch)) }
  if ($w.Anchored) {
    $i = $screen.LastIndexOf($w.Launch)
    $mine = if ($i -ge 0) { $screen.Substring($i + $w.Launch.Length) } else { $screen }
    if ($mine.Contains('server: listening on http')) { $w.Done = $true; return 'ready' }
  }
  if ($null -eq $w.Last -or $screen -cne $w.Last) { $w.Last = $screen; $w.Since = $now; return '' }
  if (-not $w.Said -and $now - $w.Since -ge $w.QuietS) { $w.Said = $true; return 'say' }
  return ''
}
# The console's lines from a window's height above the cursor down to it, each row as wide as the
# buffer (a wrapped line stays one run of text), and the cursor. Throws where the host has no buffer.
function Read-BrlConsoleTail($raw) {
  $c = $raw.CursorPosition
  $width = $raw.BufferSize.Width
  $top = [Math]::Max(0, $c.Y - $raw.WindowSize.Height + 1)
  $cells = $raw.GetBufferContents((New-Object Management.Automation.Host.Rectangle 0, $top, ($width - 1), $c.Y))
  $sb = New-Object Text.StringBuilder
  [void]$sb.Append("$($c.X),$($c.Y)|")
  for ($r = 0; $r -le $cells.GetUpperBound(0); $r++) {
    for ($k = 0; $k -le $cells.GetUpperBound(1); $k++) {
      $cell = $cells[$r, $k]
      [void]$sb.Append($cell.Character)
    }
  }
  return $sb.ToString()
}
# The watch in a runspace of this process while radiance runs in the foreground: it looks once a
# second and stops itself after 'ready'. Returns a handle for Stop-BrlFirstStartWatch, or $null when it
# could not start (the start goes on without it).
function Start-BrlFirstStartWatch($fs, $raw, [string]$launch) {
  try {
    $defs = foreach ($n in 'New-BrlFirstStartWatch', 'Step-BrlFirstStartWatch', 'Read-BrlConsoleTail', 'Write-BrlFirstStartDone') {
      "function $n {`n$((Get-Item "function:$n").ScriptBlock)`n}"
    }
    $body = {
      param($fs, $raw, $launch, $quietS, $note, $defs)
      . ([scriptblock]::Create($defs))
      $w = New-BrlFirstStartWatch $quietS $launch
      $clock = [Diagnostics.Stopwatch]::StartNew()
      while ($true) {
        Start-Sleep -Milliseconds 1000
        try { $screen = Read-BrlConsoleTail $raw } catch { return }
        $a = Step-BrlFirstStartWatch $w $screen $clock.Elapsed.TotalSeconds
        if ($a -eq 'say') {
          $lead = ''
          try { if ($raw.CursorPosition.X -ne 0) { $lead = "`n" } } catch { }
          [Console]::Out.Write("${lead}serve: $note`n")
          [Console]::Out.Flush()
        } elseif ($a -eq 'ready') {
          [void](Write-BrlFirstStartDone $fs)
          return
        }
      }
    }
    $rs = [runspacefactory]::CreateRunspace()
    $rs.Open()
    $ps = [powershell]::Create()
    $ps.Runspace = $rs
    [void]$ps.AddScript($body.ToString()).AddArgument($fs).AddArgument($raw).AddArgument($launch).AddArgument($BrlFirstStartQuietS).AddArgument($BrlFirstStartNote).AddArgument(($defs -join "`n"))
    $h = $ps.BeginInvoke()
    return [pscustomobject]@{ Ps = $ps; Rs = $rs; Handle = $h }
  } catch { return $null }
}
function Stop-BrlFirstStartWatch($watch) {
  if (-not $watch) { return }
  try { $watch.Ps.Stop() } catch { }
  try { $watch.Ps.Dispose() } catch { }
  try { $watch.Rs.Dispose() } catch { }
}
# The variable radiance runs with: BRILLIANCE_FIRST_START=1 only on a first start whose ready is recorded
# ($recorded: the console watch runs, or the Desktop app has its decision), so a start whose marker would
# never be written (-Background from a console, a redirected output) does not soften every later report;
# $null, which Set-RunEnv removes for radiance, on every other start, so a value left in the shell never
# applies.
function Get-BrlFirstStartEnv([bool]$first, [bool]$recorded) {
  return @{ BRILLIANCE_FIRST_START = $(if ($first -and $recorded) { '1' } else { $null }) }
}
# For the Desktop app: this start's decision, in the file BRILLIANCE_FIRST_START_STATE names (a fresh
# load's own folder; dashboard.py's first_start_state reads it). A file already there is replaced, never
# read, so an earlier start's decision cannot reach this one. Only a file named first-start.json in a
# folder that exists is written.
function Write-BrlFirstStartState([string]$path, $fs) {
  if (-not $path -or (Split-Path -Leaf $path) -ne 'first-start.json' -or -not (Test-Path -LiteralPath (Split-Path -Parent $path) -PathType Container)) { return $false }
  $d = [ordered]@{ schema = 1; first_start = [bool]$fs.First; copy = "$($fs.Copy)"; marker = "$($fs.Marker)"
                   quiet_s = $BrlFirstStartQuietS; note = $BrlFirstStartNote }
  $tmp = "$path.tmp-$PID"
  [IO.File]::WriteAllText($tmp, ((ConvertTo-Json $d -Compress) + "`n"), (New-Object Text.UTF8Encoding($false)))
  if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path -Force }
  [IO.File]::Move($tmp, $path)
  return $true
}

# ============================================================================== asking
# A console a person can answer in (serve.ps1's Test-CanAsk): not -NoPrompt, not a redirected input,
# not powershell -NonInteractive. BRILLIANCE_SERVE_TEST_INTERACTIVE=1 (win\tests only) asks anyway
# and reads the answers from the redirected input.
function Test-BrlCanAsk([bool]$noPrompt) {
  if ($noPrompt) { return $false }
  if ($env:BRILLIANCE_SERVE_TEST_INTERACTIVE -eq '1') { return $true }
  if (-not [Environment]::UserInteractive) { return $false }
  try { if ([Console]::IsInputRedirected) { return $false } } catch { return $false }
  if (@([Environment]::GetCommandLineArgs() | Where-Object { $_ -match '^-noni' }).Count) { return $false }
  return $true
}
function Read-BrlAnswer([string]$question, [string]$default) {
  Write-Host -NoNewline "setup: $question$(if ($default) { " [$default]" }) "
  $a = [Console]::In.ReadLine()
  if ($null -eq $a) { Write-Host ''; throw 'the input ended before setup was done; nothing was written' }
  $a = $a.Trim()
  if ($a -eq '') { return $default }
  return $a
}
# Asks until $test accepts the answer (it returns an error message, or nothing).
function Read-BrlValid([string]$question, [string]$default, [scriptblock]$test) {
  for ($i = 0; $i -lt 5; $i++) {
    $a = Read-BrlAnswer $question $default
    $why = & $test $a
    if (-not $why) { return $a }
    Write-Host "setup: $why"
  }
  throw "no usable answer to '$question'; nothing was written"
}

# Refuse obsolete runtime overrides before a probe, service or server can start.
$BrlSelectorEnv = 'BRL_BRT_PRIVATE_IMPL'
$script:BrlSelectorFirst = $null   # the first reading, @{ Value }; $null until then
$script:BrlStartRefused = $false   # a selector or a radiance start was refused: no caller goes on past it

# The reason radiance would refuse this value, or '' when it runs it (win\brt\runtime.cpp,
# parse_selector and implemented). The value itself is never repeated.
function Get-BrlSelectorRefusal([string]$value) {
  if ($value.Length -eq 0) { return '' }
  return "$BrlSelectorEnv is retired. Unset it and restart. This build runs only Brilliance Runtime"
}

# Called before each radiance process the launcher starts. The first call reads the value and refuses
# one radiance would refuse; each later call refuses a value that has changed since. It throws the
# reason and what to do, and sets $script:BrlStartRefused for a caller that would otherwise go on past a
# failed card list.
function Assert-BrlSelector {
  $v = "$([Environment]::GetEnvironmentVariable($BrlSelectorEnv, 'Process'))"
  if ($null -ne $script:BrlSelectorFirst) {
    if (-not [string]::Equals($v, $script:BrlSelectorFirst.Value, [StringComparison]::Ordinal)) {
      $script:BrlStartRefused = $true
      throw ("$BrlSelectorEnv changed in this process after the launcher first read it, so the radiance processes still to " +
             "start would not run what was checked, or what those already started run. Nothing more was started. Set it, " +
             "or leave it unset, in the shell before the launcher starts, then start again")
    }
    return
  }
  $why = Get-BrlSelectorRefusal $v
  if ($why) {
    $script:BrlStartRefused = $true
    throw "$why. Nothing was started"
  }
  $script:BrlSelectorFirst = [pscustomobject]@{ Value = $v }
}

# A card probe (radiance --list-cards) that exited 2 and wrote nothing: radiance refused to start before
# it asked any card (a runtime selector it does not take, for one). It says why on its own console,
# which the hidden probe's is.
function Get-BrlProbeRefusal([string]$exe) {
  $script:BrlStartRefused = $true
  return ("radiance refused to start the card probe (exit 2, nothing written; no card was asked). It says why on its own " +
          "console: run & '$exe' --list-cards in a PowerShell window, correct what it names, then start again")
}

# ============================================================================== the cards
# Each card HIP shows (radiance --list-cards, in a hidden process of its own with a time limit; never
# ended by force), with its name and memory from the display adapter's registry entry, by PCI bus.
# BRILLIANCE_SERVE_TEST_DEVICES (win\tests) stands in for the HIP runtime, INDEX:BUS:INTEGRATED,...
function Get-BrlCards([string]$exe) {
  # The runtime selector first, before even a test's table: radiance would refuse to list the cards.
  Assert-BrlSelector
  $cards = @()
  $fake = $env:BRILLIANCE_SERVE_TEST_DEVICES
  if ($fake) {
    if ($fake -eq 'none') { return @() }
    foreach ($t in ($fake -split ',')) {
      $f = $t -split ':'
      $cards += [pscustomobject]@{ Bus = [int]$f[1]; Integrated = ($f[2] -eq '1'); Name = ''; VramGiB = $null }
    }
    return $cards
  }
  if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { throw "no radiance.exe at $exe to ask for the cards" }
  $out = Join-Path ([IO.Path]::GetTempPath()) ("brilliance-setup-cards-$PID-" + [Guid]::NewGuid().ToString('N').Substring(0, 8) + '.txt')
  # No zone check on the shell start (issue #22; serve.ps1's Get-HipDevices says why): a downloaded
  # package's radiance.exe would otherwise raise a security warning, hidden in a hidden PowerShell.
  $savedZone = [Environment]::GetEnvironmentVariable('SEE_MASK_NOZONECHECKS', 'Process')
  [Environment]::SetEnvironmentVariable('SEE_MASK_NOZONECHECKS', '1', 'Process')
  try {
    $p = Start-Process -FilePath $exe -ArgumentList "--list-cards --out `"$out`" --for-pid $PID" -WindowStyle Hidden -PassThru
  } finally { Set-BrlProcessEnv 'SEE_MASK_NOZONECHECKS' $savedZone }
  # Its handle now, so the exit code can still be read after the probe has gone.
  try { $null = $p.Handle } catch { }
  if (-not $p.WaitForExit(60000)) { throw "the HIP runtime did not answer within 60 s while listing the cards (pid $($p.Id), left running); close other GPU programs and try again" }
  $rc = $null
  try { $rc = $p.ExitCode } catch { }
  $lines = @()
  if (Test-Path -LiteralPath $out) { $lines = @([IO.File]::ReadAllLines($out)); Remove-Item -LiteralPath $out -Force -ErrorAction SilentlyContinue }
  if ($rc -eq 2 -and -not $lines.Count) { throw (Get-BrlProbeRefusal $exe) }
  foreach ($l in $lines) {
    if ($l -match '^error (.*)$') { throw "the HIP runtime answered $($Matches[1])" }
    if ($l -match '^device (\d+) [0-9a-fA-F]+:([0-9a-fA-F]+):\S* (-?\d+)$') {
      $cards += [pscustomobject]@{ Bus = [Convert]::ToInt32($Matches[2], 16); Integrated = ($Matches[3] -eq '1'); Name = ''; VramGiB = $null }
    }
  }
  try {
    foreach ($d in @(Get-PnpDevice -Class Display -PresentOnly -ErrorAction Stop)) {
      $bus = Get-BrlPciBus $d.InstanceId
      if ($bus -lt 0) { continue }
      $c = @($cards | Where-Object { $_.Bus -eq $bus }) | Select-Object -First 1
      if (-not $c) { continue }
      $c.Name = "$($d.FriendlyName)"
      $drv = "$((Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName DEVPKEY_Device_Driver -ErrorAction SilentlyContinue).Data)"
      if ($drv) {
        $m = (Get-ItemProperty -LiteralPath "HKLM:\SYSTEM\CurrentControlSet\Control\Class\$drv" -Name 'HardwareInformation.qwMemorySize' -ErrorAction SilentlyContinue).'HardwareInformation.qwMemorySize'
        if ($m) { $c.VramGiB = [Math]::Round([double]$m / 1GB, 1) }
      }
    }
  } catch { }
  return $cards
}
# A PnP device's PCI bus: DEVPKEY_Device_BusNumber, a number in every Windows language, else the
# first number after "bus" in DEVPKEY_Device_LocationInfo, whose words follow the Windows language
# ("PCI bus 3, ..." in English, "PCI-Bus 3, ..." in German: issue #22). -1 when neither reads.
function ConvertFrom-BrlPciLocation([string]$loc) {
  if ($loc -match '(?i)\bbus\b\D*?(\d+)') { return [int]$Matches[1] }
  return -1
}
function Get-BrlPciBus([string]$instanceId) {
  $n = (Get-PnpDeviceProperty -InstanceId $instanceId -KeyName DEVPKEY_Device_BusNumber -ErrorAction SilentlyContinue).Data
  if ($null -ne $n -and "$n" -match '^\d+$') { return [int]"$n" }
  return (ConvertFrom-BrlPciLocation "$((Get-PnpDeviceProperty -InstanceId $instanceId -KeyName DEVPKEY_Device_LocationInfo -ErrorAction SilentlyContinue).Data)")
}
function Format-BrlCard($c) {
  $s = "PCI bus $($c.Bus)"
  if ($c.Name) { $s += ": $($c.Name)" }
  if ($c.VramGiB) { $s += ", $($c.VramGiB) GiB" }
  if ($c.Integrated) { $s += ' (integrated)' }
  return $s
}
# {"order": [...], "1": [...], "2": [...], ...}: the first N of the order for each N.
function New-BrlCardsMap([int[]]$order) {
  $m = [ordered]@{ order = @($order) }
  for ($n = 1; $n -le $order.Count; $n++) { $m["$n"] = @($order[0..($n - 1)]) }
  return $m
}

# ============================================================================== -Setup
# $a: Profile, ModelDir, Bus, Port, Listen, ApiKey, Channel, UpdateCheck, LogDir (empty when not
# given), NoPrompt, Show, Exe, PackageDir, UserDir. Returns the exit code.
function Invoke-BrlSetup([hashtable]$a) {
  $path = Join-Path $a.UserDir 'settings.json'
  $s = Read-BrlSettings $path
  foreach ($n in $s.Notes) { Write-Host "setup: note: $n" }
  if ($a.Show) {
    Write-Host "setup: settings file $path$(if (-not $s.Exists) { ' (not written yet: every value is a default)' })"
    $e = Get-BrlEffective $s
    $label = [ordered]@{ model_dir = 'model folder'; cards = 'cards'; port = 'port'; listen = 'listen'; api_key = 'API key'
                         update_channel = 'update channel'; update_check = 'update check'; profile_default = 'default profile'; log_dir = 'log folder' }
    foreach ($k in $label.Keys) {
      $v = $e[$k].Value
      $shown = $(if ($k -eq 'update_check') { $(if ($v) { 'on' } else { 'off' }) }
                 elseif ($null -eq $v -or "$v" -eq '') { $(switch ($k) { 'profile_default' { 'none: name one' } 'log_dir' { 'the current folder' } default { "the profile's" } }) }
                 elseif ($k -eq 'listen') { "$v ($(ConvertTo-BrlListen $v))" } else { "$v" })
      Write-Host ("  {0,-16} {1}  ({2})" -f $label[$k], $shown, $e[$k].Source)
    }
    if ($e.cards.Source -eq 'HIP_VISIBLE_DEVICES') { Write-Host '  (HIP_VISIBLE_DEVICES is set in this shell: it chooses the cards, and settings.json''s cards are not used)' }
    return 0
  }
  # The runtime selector (above) before anything -Setup does: it asks radiance for the cards.
  Assert-BrlSelector
  if ($s.Newer) { throw "$path was written by a newer Brilliance; -Setup does not rewrite it. Edit it by hand, or use that version's -Setup" }
  $ask = Test-BrlCanAsk ([bool]$a.NoPrompt)
  if (-not $ask -and -not $a.NoPrompt) { throw 'there is no console to ask in. Give the values with -NoPrompt: serve.ps1 -Setup -NoPrompt -ModelDir <folder> -Bus <buses> -Port <port> -Listen local|lan -ApiKey off|env:NAME|file:PATH -Channel stable|prerelease -UpdateCheck on|off' }
  # Start from the file as it is, unknown keys included.
  $d = [ordered]@{}
  if ($s.Data) { foreach ($p in $s.Data.PSObject.Properties) { $d[$p.Name] = $p.Value } }
  $d['schema'] = $BrlSettingsSchema
  $e = Get-BrlEffective $s

  # ---- the model folder
  $md = $a.ModelDir
  if (-not $md -and $ask) {
    $md = Read-BrlValid 'Model folder (where -Fetch downloads models)' "$($e.model_dir.Value)" { param($x) if (-not $x) { 'give a folder' } }
  }
  if ($md) {
    $md = [IO.Path]::GetFullPath($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($md))
    [void][IO.Directory]::CreateDirectory($md)
    $probe = Join-Path $md ".brilliance-write-test-$PID"
    try { [IO.File]::WriteAllText($probe, 'x'); [IO.File]::Delete($probe) } catch { throw "the model folder $md cannot be written to ($($_.Exception.Message))" }
    $free = (New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($md))).AvailableFreeSpace
    Write-Host ("setup: model folder {0}: writable, {1:N0} GiB free" -f $md, ($free / 1GB))
    if ($free -lt 20GB) { Write-Host 'setup: note: under 20 GiB free there; most models need much more (README, "Get a model")' }
    $d['model_dir'] = $md
  }

  # ---- the cards
  $exe = $a.Exe
  $cards = @()
  $why = ''
  # A card list that failed is noted and -Setup goes on; a refused radiance start stops it, nothing written.
  try { $cards = @(Get-BrlCards $exe) } catch { if ($script:BrlStartRefused) { throw }; $why = "$($_.Exception.Message)" }
  $discrete = @($cards | Where-Object { -not $_.Integrated })
  if ($cards.Count) {
    Write-Host 'setup: the cards HIP shows:'
    foreach ($c in $cards) { Write-Host "  $(Format-BrlCard $c)" }
  } elseif ($why) { Write-Host "setup: the cards could not be listed ($why)" }
  $order = $null
  $parseBuses = { param($x) @("$x" -split '[,\s]+' | Where-Object { $_ } | ForEach-Object { if ($_ -match '^\d+$') { [int]$_ } elseif ($_ -match '^0x([0-9a-fA-F]+)$') { [Convert]::ToInt32($Matches[1], 16) } else { -1 } }) }
  $checkBuses = {
    param($x)
    $b = @(& $parseBuses $x)
    if (-not $b.Count -or @($b | Where-Object { $_ -lt 0 -or $_ -gt 255 }).Count) { return 'give PCI bus numbers, comma-separated (3,9)' }
    if (@($b | Select-Object -Unique).Count -ne $b.Count) { return 'each bus once' }
    if ($discrete.Count) {
      $unknown = @($b | Where-Object { $_ -notin @($discrete | ForEach-Object { $_.Bus }) })
      if ($unknown.Count) { return "no discrete card on PCI bus $($unknown -join ', ') (the cards are on $((@($discrete | ForEach-Object { $_.Bus })) -join ', '))" }
    }
    return ''
  }
  if ($a.Bus) {
    $err = & $checkBuses $a.Bus
    if ($err) { throw "-Bus $($a.Bus): $err" }
    $order = @(& $parseBuses $a.Bus)
  } elseif ($ask -and $discrete.Count -gt 1) {
    $cur = Get-BrlSetting $s 'cards'
    $def = $(if ($cur -and $cur.PSObject.Properties['order']) { (@($cur.order)) -join ',' } else { (@($discrete | Sort-Object Bus | ForEach-Object { $_.Bus })) -join ',' })
    Write-Host 'setup: the order to use the cards in: a profile for one card takes the first, for two the first two, and so on.'
    Write-Host 'setup: a card on an x4 link (a riser or an x4 slot) is best last: cards that share a model wait on the slowest link, and a riser card is steadier with some memory left free.'
    $order = @(& $parseBuses (Read-BrlValid 'Card order, by PCI bus' $def $checkBuses))
  } elseif ($discrete.Count -eq 1 -and -not (Get-BrlSetting $s 'cards')) {
    $order = @($discrete[0].Bus)
  }
  if ($order) { $d['cards'] = New-BrlCardsMap $order }

  # ---- the listener and the key
  $port = $a.Port
  if (-not $port -and $ask) {
    $port = [int](Read-BrlValid 'Port' "$(if ($e.port.Value) { $e.port.Value } else { 8000 })" { param($x) $n = 0; if (-not [int]::TryParse($x, [ref]$n) -or $n -lt 1 -or $n -gt 65535) { 'a port number from 1 to 65535' } })
  }
  if ($port) {
    if ($port -lt 1 -or $port -gt 65535) { throw "-Port ${port}: a port number from 1 to 65535" }
    $d['port'] = [int]$port
  }
  $listen = $a.Listen
  if (-not $listen -and $ask) {
    $cl = $(if ($e.listen.Value) { $e.listen.Value } else { 'local' })
    $listen = Read-BrlValid 'Listen on this machine only (local) or the local network (lan)' $cl { param($x) if (-not (Test-BrlListen $x)) { 'local, lan, or an IP address' } }
  }
  if ($listen) {
    if (-not (Test-BrlListen $listen)) { throw "-Listen ${listen}: local, lan, or an IP address" }
    $d['listen'] = $listen
  }
  $key = $a.ApiKey
  if (-not $key -and $ask) {
    $ck = $(if ($e.api_key.Value) { $e.api_key.Value } else { 'off' })
    $key = Read-BrlValid 'API key: off, env:NAME (an environment variable holds it) or file:PATH (a file holds only it); never the key itself' $ck {
      param($x) if (-not (Test-BrlApiKey $x)) { 'off, env:NAME or file:PATH; the key itself is never written here' } }
  }
  if ($key) {
    if (-not (Test-BrlApiKey $key)) { throw '-ApiKey takes off, env:NAME or file:PATH; the key itself is never written to settings.json' }
    if ($key -like 'file:*') { $null = Read-BrlKeyFile $key.Substring(5) }
    $d['api_key'] = $key
  }
  $effListen = $(if ($d.Contains('listen')) { ConvertTo-BrlListen $d['listen'] } else { '' })
  $effKey = $(if ($d.Contains('api_key')) { $d['api_key'] } else { '' })
  if ($effListen -and $effListen -notin '127.0.0.1', 'localhost', '::1' -and (-not $effKey -or $effKey -eq 'off')) {
    Write-Host "setup: note: listening on $effListen with no API key: anything that reaches the port can use the server"
  }

  # ---- updates, the default profile, the log folder
  $ch = $a.Channel
  if (-not $ch -and $ask) { $ch = Read-BrlValid 'Update channel: stable or prerelease' "$($e.update_channel.Value)" { param($x) if ($x -notin 'stable', 'prerelease') { 'stable or prerelease' } } }
  if ($ch) {
    if ($ch -notin 'stable', 'prerelease') { throw "-Channel ${ch}: stable or prerelease" }
    $d['update_channel'] = $ch
  }
  $uc = $a.UpdateCheck
  if (-not $uc -and $ask) {
    $cu = $(if ($null -eq (Get-BrlSetting $s 'update_check') -or (Get-BrlSetting $s 'update_check')) { 'on' } else { 'off' })
    $uc = Read-BrlValid 'Check for a new release once a day at start (on or off; it never downloads by itself)' $cu { param($x) if ($x -notin 'on', 'off') { 'on or off' } }
  }
  if ($uc) {
    if ($uc -notin 'on', 'off') { throw "-UpdateCheck ${uc}: on or off" }
    $d['update_check'] = ($uc -eq 'on')
  }
  if ($a.Profile) {
    if ($a.Profile -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]*$') { throw "the default profile '$($a.Profile)': a profile's name, as in profiles\" }
    $d['profile_default'] = $a.Profile
  }
  if ($a.LogDir) { $d['log_dir'] = [IO.Path]::GetFullPath($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($a.LogDir)) }

  # ---- the summary, the file
  # As it will read back: the checks and the summary see exactly what is written.
  $obj = ConvertFrom-Json ($d | ConvertTo-Json -Depth 6)
  Assert-BrlSettingValues $obj $path
  Write-Host "setup: settings for $path"
  foreach ($k in $BrlSettingsKeys) {
    if ($k -eq 'schema' -or -not $obj.PSObject.Properties[$k]) { continue }
    $v = $obj.$k
    $shown = $(if ($k -eq 'cards') { Format-BrlCards $v } elseif ($v -is [bool]) { "$v".ToLowerInvariant() } else { "$v" })
    Write-Host ("  {0,-16} {1}" -f $k, $shown)
  }
  if ($ask) {
    $ok = Read-BrlValid 'Write these settings? (y/n)' 'y' { param($x) if ($x -notmatch '^(y|yes|n|no)$') { 'y or n' } }
    if ($ok -match '^n') { Write-Host 'setup: nothing was written'; return 1 }
  }
  Write-BrlSettings $path $d
  Write-Host "setup: wrote $path"
  if ($ask -and $d.Contains('model_dir') -and $env:BRILLIANCE_HF_CACHE -ne $d['model_dir']) {
    $u = Read-BrlValid "Also set BRILLIANCE_HF_CACHE=$($d['model_dir']) for your Windows account (tools other than serve.ps1 read it)? (y/n)" 'n' { param($x) if ($x -notmatch '^(y|yes|n|no)$') { 'y or n' } }
    if ($u -match '^y') {
      # Never from a test: the answers there are fed in, and the account is the tester's.
      if ($env:BRILLIANCE_SERVE_TEST_INTERACTIVE -eq '1') { Write-Host 'setup: (a test: BRILLIANCE_HF_CACHE would be set for the account here)' }
      else {
        [Environment]::SetEnvironmentVariable('BRILLIANCE_HF_CACHE', $d['model_dir'], 'User')
        Write-Host 'setup: set for your account; new PowerShell windows have it'
      }
    }
  }

  # ---- what to run next
  $rec = $null
  $rp = Join-Path $a.PackageDir 'libexec\brilliance\recommended.json'
  if (Test-Path -LiteralPath $rp -PathType Leaf) {
    try { $rec = ConvertFrom-Json ([IO.File]::ReadAllText($rp, [Text.Encoding]::UTF8)) } catch { }
  }
  $n = $(if ($order) { $order.Count } elseif ($discrete.Count) { $discrete.Count } else { 0 })
  if ($rec) {
    $gib = { param($x) if ($null -ne $x) { " ($x GiB to download)" } else { '' } }
    Write-Host "setup: a quick first test: .\serve.ps1 $($rec.first_test.profile) -Fetch$(& $gib $rec.first_test.download_gib)"
    $fit = @(@(1, 2, 4) | Where-Object { $_ -le [Math]::Max($n, 1) })
    $use = $fit[-1]
    $sug = $(if ($rec.suggested.PSObject.Properties["$use"]) { $rec.suggested."$use" } else { $null })
    $mine = @($rec.recommended | Where-Object { $_.tp -eq $use })
    if ($sug) {
      $se = @($mine | Where-Object { $_.profile -eq $sug }) | Select-Object -First 1
      Write-Host "setup: recommended for $use card$(if ($use -gt 1) { 's' }): .\serve.ps1 $sug -Fetch$(& $gib $se.download_gib)"
    }
    $others = @($mine | Where-Object { $_.profile -ne $sug })
    if ($others.Count) { Write-Host "setup: also for $use card$(if ($use -gt 1) { 's' }): $((@($others | ForEach-Object { "$($_.profile)$(& $gib $_.download_gib)" })) -join ', ')" }
    Write-Host 'setup: README.md, "Recommended models", has every family and its speed'
  } else {
    Write-Host 'setup: next: .\serve.ps1 <profile> -Fetch (README.md, "Recommended models", names one for your cards)'
  }
  return 0
}
