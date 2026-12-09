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

# ============================================================================== the cards
# Each card HIP shows (radiance --list-cards, in a hidden process of its own with a time limit; never
# ended by force), with its name and memory from the display adapter's registry entry, by PCI bus.
# BRILLIANCE_SERVE_TEST_DEVICES (win\tests) stands in for the HIP runtime, INDEX:BUS:INTEGRATED,...
function Get-BrlCards([string]$exe) {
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
  $p = Start-Process -FilePath $exe -ArgumentList "--list-cards --out `"$out`" --for-pid $PID" -WindowStyle Hidden -PassThru
  if (-not $p.WaitForExit(60000)) { throw "the HIP runtime did not answer within 60 s while listing the cards (pid $($p.Id), left running); close other GPU programs and try again" }
  $lines = @()
  if (Test-Path -LiteralPath $out) { $lines = @([IO.File]::ReadAllLines($out)); Remove-Item -LiteralPath $out -Force -ErrorAction SilentlyContinue }
  foreach ($l in $lines) {
    if ($l -match '^error (.*)$') { throw "the HIP runtime answered $($Matches[1])" }
    if ($l -match '^device (\d+) [0-9a-fA-F]+:([0-9a-fA-F]+):\S* (-?\d+)$') {
      $cards += [pscustomobject]@{ Bus = [Convert]::ToInt32($Matches[2], 16); Integrated = ($Matches[3] -eq '1'); Name = ''; VramGiB = $null }
    }
  }
  try {
    foreach ($d in @(Get-PnpDevice -Class Display -PresentOnly -ErrorAction Stop)) {
      $loc = "$((Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName DEVPKEY_Device_LocationInfo -ErrorAction Stop).Data)"
      if ($loc -notmatch '^PCI bus (\d+),') { continue }
      $c = @($cards | Where-Object { $_.Bus -eq [int]$Matches[1] }) | Select-Object -First 1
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
  try { $cards = @(Get-BrlCards $exe) } catch { $why = "$($_.Exception.Message)" }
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
