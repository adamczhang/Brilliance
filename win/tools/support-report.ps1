#Requires -Version 5.1
<#
.SYNOPSIS
  Prepare a local Brilliance support report or send a reviewed report to the support service.
.DESCRIPTION
  -Prepare reads the specified local artifacts and writes redacted copies and a manifest.
  Review the copies and manifest before attaching them to GitHub or passing report.json to -Upload.
  -Upload requires a ticket file from the support site and confirms the policy before sending.
#>
[CmdletBinding(DefaultParameterSetName='Prepare')]
param(
  [Parameter(ParameterSetName='Prepare')][switch]$Prepare,
  [Parameter(ParameterSetName='Prepare')][ValidateRange(1,9007199254740991)][long]$Issue,
  [Parameter(ParameterSetName='Prepare')][ValidateNotNullOrEmpty()][string]$Log,
  [Parameter(ParameterSetName='Prepare')][ValidateNotNullOrEmpty()][string]$Profile,
  [Parameter(ParameterSetName='Prepare')][ValidateNotNullOrEmpty()][string]$BetterBench,
  [Parameter(ParameterSetName='Prepare')][ValidateNotNullOrEmpty()][string]$OutputDirectory = '.\support-report',
  [Parameter(ParameterSetName='Prepare')][switch]$KeepPromptText,
  [Parameter(ParameterSetName='Prepare')][switch]$Zip,
  [Parameter(ParameterSetName='Prepare')][switch]$Force,
  [Parameter(Mandatory,ParameterSetName='Upload')][switch]$Upload,
  [Parameter(Mandatory,ParameterSetName='Upload')][ValidateNotNullOrEmpty()][string]$PreparedReport,
  [Parameter(Mandatory,ParameterSetName='Upload')][ValidateNotNullOrEmpty()][string]$TicketFile,
  [Parameter(ParameterSetName='Upload')][switch]$ConfirmUpload
)
$ErrorActionPreference = 'Stop'
$utf8 = [Text.UTF8Encoding]::new($false, $true)
$marker = '[redacted]'
$policyPath = Join-Path $PSScriptRoot '..\support\contract\v1\policy.json'
if (-not [IO.File]::Exists($policyPath)) {
  $policyPath = Join-Path $PSScriptRoot '..\libexec\brilliance\support-v1.json'
}
$policy = [IO.File]::ReadAllText($policyPath, $utf8) | ConvertFrom-Json

function Get-LocalPath([string]$Path, [string]$Label) {
  # Check each ancestor before accessing any descendant. A mapped drive or a
  # symlink can otherwise turn an apparently local input into a network read.
  if ($Path -match '^[\\/]{2}|^[^\\/:]+::') { throw "$Label must be on a local drive." }
  if ($PWD.Provider.Name -ne 'FileSystem') { throw 'Run from a local FileSystem directory.' }
  $full = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path)
  if ($full -notmatch '^[A-Z]:\\[^:]*$') { throw "$Label must be on a local drive." }
  $root = [IO.Path]::GetPathRoot($full)
  $drive = [IO.DriveInfo]::new($root)
  if ($drive.DriveType -notin 'Fixed','Removable','Ram') { throw "$Label must be on a local drive." }
  $part = $root
  foreach ($segment in ($full.Substring($root.Length) -split '\\' | Where-Object { $_ })) {
    $part = [IO.Path]::Combine($part, $segment)
    try { $attributes = [IO.File]::GetAttributes($part) }
    catch [IO.FileNotFoundException] { break }
    catch [IO.DirectoryNotFoundException] { break }
    if ($attributes -band [IO.FileAttributes]::ReparsePoint) {
      throw "$Label uses a link or placeholder. Use the file's local path."
    }
  }
  return $full
}

function Read-Bytes([string]$Path, [int]$Limit, [string]$Label) {
  try { $file = [IO.File]::Open($Path, 'Open', 'Read', 'Read') }
  catch { throw "$Label could not be opened as a readable file." }
  try {
    if ($file.Length -gt $Limit) { throw "$Label exceeds the $Limit-byte limit." }
    $reader = [IO.BinaryReader]::new($file)
    $bytes = $reader.ReadBytes($Limit + 1)
    if ($bytes.Length -gt $Limit) { throw "$Label exceeds the $Limit-byte limit." }
    return ,$bytes
  } finally { $file.Dispose() }
}

function Read-Text([byte[]]$Bytes, [string]$Label, [switch]$NoBom) {
  try { $value = $utf8.GetString($Bytes) }
  catch { throw "$Label must be valid UTF-8." }
  if ($value.IndexOf([char]0) -ge 0) { throw "$Label contains a NUL byte." }
  if ($value.Length -and $value[0] -eq [char]0xFEFF) {
    if ($NoBom) { throw "$Label must be UTF-8 without a BOM." }
    $value = $value.Substring(1)
  }
  return $value
}

function Read-Json([string]$Value, [string]$Label) {
  try {
    $command = Get-Command ConvertFrom-Json
    if ($command.Parameters.ContainsKey('DateKind')) {
      $result = ConvertFrom-Json -InputObject $Value -DateKind String
    } else {
      $result = ConvertFrom-Json -InputObject $Value
    }
    if ($Value -notmatch '^\s*\{' -or $result -isnot [pscustomobject]) { throw 'Expected a JSON object.' }
    return $result
  } catch { throw "$Label must be a valid JSON object." }
}

function Get-Sha256([byte[]]$Bytes) {
  $sha = [Security.Cryptography.SHA256]::Create()
  try { return [BitConverter]::ToString($sha.ComputeHash($Bytes)).Replace('-','').ToLowerInvariant() }
  finally { $sha.Dispose() }
}

function Add-Removal($Counts, [string]$Kind) {
  if (-not $Counts.Contains($Kind)) { $Counts[$Kind] = 0 }
  $Counts[$Kind]++
}

# Keep these names shared across JSON keys and text settings. A token count,
# model hash or a file named "*-tokenizer" is not a credential.
$names = [ordered]@{
  authorization_header = '(?:proxy[-_ ]?)?authorization'
  api_key_or_token = '(?:(?:[A-Za-z][A-Za-z0-9]*[-_])*(?:api[-_ ]?key|access[-_ ]?token|refresh[-_ ]?token|auth[-_ ]?token|bearer[-_ ]?token)|(?:hf|gh|github|huggingface|openai|cloudflare)[-_ ]?token|token|client[-_ ]?secret|secret)'
  password = '(?:(?:[A-Za-z][A-Za-z0-9]*[-_])*(?:password|passwd)|pwd)'
  private_setting = '(?:(?:[A-Za-z][A-Za-z0-9]*[-_])*api[-_ ]?key[-_ ]?(?:env|file)|private[-_][A-Za-z0-9_-]+|cookie|set[-_ ]?cookie|host[-_ ]?name|computer[-_ ]?name|user[-_ ]?name|tenant[-_ ]?id|proxy[-_ ]?url|endpoint)'
}
$scalar = @'
"(?:\\.|[^"\\\r\n])*"?|'(?:''|[^'\r\n])*'?|[^\s,;}\]]+
'@
$rules = [ordered]@{
  branded_token = '\b(?:hf_[A-Za-z0-9]{16,}|gh[pousr]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{16,}|sk-(?:proj-)?[A-Za-z0-9_-]{16,})\b'
  windows_user = '(?im)(?<head>\b[A-Z]:[\\/]+Users[\\/]+)[^\\/:*"<>|\r\n]+(?=[\\/"]|\r?$)'
  ipv6 = '(?i)(?<![\w:])(?:[0-9a-f]{0,4}:){2,}(?:[0-9]{1,3}(?:\.[0-9]{1,3}){3}|[0-9a-f]{0,4})(?:%[A-Za-z0-9_.-]+)?(?![\w:]|\.[0-9])'
  ipv4 = '(?<![\w.])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![\w]|\.[0-9])'
}
$regexTimeout = [TimeSpan]::FromSeconds(5)

function Hide-Text([string]$Value, $Counts, [switch]$Yaml, [switch]$LogText) {
  if ($LogText -and -not $KeepPromptText) {
    # core/server/server.cpp logs the single-line, sanitized last_user excerpt here.
    $debug = '(?m)(?<head>^(?:[^\r\n]*?[ \t])?(?:D(?:\[[^\r\n\]]+\])*\s+(?:\S*server\.cpp:\d+\s+)?|\[DEBUG\]\s+)req\s+\S+\s+last user:[ \t]*)[^\r\n]+'
    $Value = [regex]::Replace($Value, $debug, {
      param($m) Add-Removal $Counts 'debug_prompt'
      $m.Groups['head'].Value + $marker
    }, 'None', $regexTimeout)
  }
  if ($LogText) {
    $header = '(?im)(?<head>^[ \t]*(?:proxy[-_ ]?)?authorization[ \t]*:[ \t]*)[^\r\n]+'
    $Value = [regex]::Replace($Value, $header, {
      param($m) Add-Removal $Counts 'authorization_header'
      $m.Groups['head'].Value + $marker
    }, 'None', $regexTimeout)
  }
  foreach ($kind in $names.Keys) {
    $name = $names[$kind]
    if ($Yaml) {
      # Brilliance's profile mapping syntax plus YAML literal/folded blocks.
      $line = '(?im)^(?<head>(?<indent>[ \t]*)(?:-[ \t]+)?["'']?(?:' + $name +
              ')["'']?[ \t]*:[ \t]*)(?:(?:[|>][^\r\n]*|(?=\r?$))(?:\r?\n(?:\k<indent>[ \t]+[^\r\n]*|[ \t]*(?=\r?$)))*|[^\r\n]+)'
      $Value = [regex]::Replace($Value, $line, {
        param($m) Add-Removal $Counts $kind
        $m.Groups['head'].Value + '"' + $marker + '"'
      }, 'None', $regexTimeout)
    }
    $end = if ($kind -eq 'authorization_header') { '(?:[A-Za-z]+[ \t]+)?' + $scalar.Trim() } else { $scalar.Trim() }
    # Bare space is a setting delimiter only for command-line flags.
    $pattern = '(?i)(?<head>(?<![\w-])(?:(?:\$env:)?["'']?(?:' + $name +
               ')(?![\w-])["'']?[ \t]*[=:][ \t]*|--?(?:' + $name + ')(?![\w-])[ \t]+))'
    $Value = [regex]::Replace($Value, $pattern + '(?!(?:"|\x27)?\[redacted\])(?:' + $end + ')', {
      param($m) Add-Removal $Counts $kind
      $head = $m.Groups['head'].Value
      if ($Yaml) { return $head + '"' + $marker + '"' }
      return $head + $marker
    }, 'None', $regexTimeout)
  }
  $Value = [regex]::Replace($Value, '(?i)(?<head>\bhttps?://)[^\s/@]+@[^\s/]+', {
    param($m) Add-Removal $Counts 'url_userinfo'
    $m.Groups['head'].Value + $marker + '@' + ($m.Value -split '@', 2)[1]
  }, 'None', $regexTimeout)
  foreach ($kind in $rules.Keys) {
    $Value = [regex]::Replace($Value, $rules[$kind], {
      param($m)
      if ($kind -in 'ipv4','ipv6') {
        $ip = $null
        $candidate = ($m.Value -split '%', 2)[0]
        if (-not [Net.IPAddress]::TryParse($candidate, [ref]$ip)) { return $m.Value }
      }
      Add-Removal $Counts $kind
      return $m.Groups['head'].Value + $marker
    }, 'None', $regexTimeout)
  }
  return $Value
}

function Test-StringBound([string]$Value, [int]$Limit) {
  if ($Value.Length -le $Limit) { return $true }
  $pairs = [regex]::Matches($Value, '[\uD800-\uDBFF][\uDC00-\uDFFF]').Count
  return ($Value.Length - $pairs -le $Limit)
}

function Test-Measurement($Value, [double]$Max, [switch]$Whole) {
  if ($Value -is [int] -or $Value -is [long]) { return ($Value -ge 0 -and $Value -le $Max) }
  # Windows PowerShell parses fractional JSON numbers as Decimal.
  return (-not $Whole -and ($Value -is [decimal] -or $Value -is [double]) -and $Value -ge 0 -and $Value -le $Max)
}

function Assert-BenchRows([object[]]$Rows, [string]$Phase) {
  $limits = $policy.betterbench
  $fields = $limits.phases.$Phase
  foreach ($row in $Rows) {
    if ($row -isnot [pscustomobject]) { throw "BetterBench $Phase rows must be objects." }
    foreach ($field in $row.PSObject.Properties) {
      $name = $field.Name
      $value = $field.Value
      $stringLimit = $fields.strings.PSObject.Properties[$name]
      $valid = switch -CaseSensitive ($name) {
        { $_ -cin $fields.booleans } { $value -is [bool]; break }
        { $null -ne $stringLimit -and $_ -ceq $stringLimit.Name } {
          $null -eq $value -or ($value -is [string] -and (Test-StringBound $value $stringLimit.Value)); break
        }
        { $_ -cin $fields.counts } { $null -eq $value -or (Test-Measurement $value $limits.max_count -Whole); break }
        { $_ -cin $fields.numbers } { $null -eq $value -or (Test-Measurement $value $limits.numeric_max); break }
        { $_ -cin $fields.count_series -or $_ -cin $fields.number_series } {
          $whole = $_ -cin $fields.count_series
          $max = if ($whole) { $limits.max_count } else { $limits.numeric_max }
          $ok = $value -is [array] -and $value.Count -le $limits.max_series_items
          if ($ok) {
            foreach ($sample in $value) {
              if (-not (Test-Measurement $sample $max -Whole:$whole)) { $ok = $false; break }
            }
          }
          $ok; break
        }
        default { $false }
      }
      if (-not $valid) { throw "BetterBench $Phase has an unknown or out-of-bounds row field." }
    }
  }
}

function Assert-BetterBench($Bench) {
  $version = $Bench.PSObject.Properties['schema']
  if (-not $version -or $version.Name -cne 'schema' -or
      $version.Value -isnot [ValueType] -or $version.Value -is [double] -or
      $version.Value -is [bool] -or $version.Value -ne $policy.artifacts.betterbench.schema) {
    throw 'Unsupported BetterBench schema. Expected schema 2.'
  }
  $limits = $policy.betterbench
  foreach ($phase in 'prefill','concurrency') {
    $entry = $Bench.PSObject.Properties[$phase]
    if (-not $entry) { continue }
    if ($entry.Name -cne $phase -or $entry.Value -isnot [array] -or $entry.Value.Count -gt $limits.max_phase_rows) {
      throw "BetterBench $phase must be an array within the row limit."
    }
    Assert-BenchRows -Rows $entry.Value -Phase $phase
  }
  $single = $Bench.PSObject.Properties['single_stream']
  if ($single) {
    if ($single.Name -cne 'single_stream' -or $single.Value -isnot [pscustomobject]) {
      throw 'BetterBench single_stream must be a category object.'
    }
    $categories = @($single.Value.PSObject.Properties)
    if ($categories.Count -gt $limits.max_categories) { throw 'BetterBench exceeds its category limit.' }
    $rows = 0
    foreach ($category in $categories) {
      if (-not (Test-StringBound $category.Name $limits.max_category_chars) -or $category.Value -isnot [array]) {
        throw 'BetterBench single_stream has an invalid category name or record list.'
      }
      $rows += $category.Value.Count
      if ($rows -gt $limits.max_phase_rows) { throw 'BetterBench single_stream exceeds its row limit.' }
      Assert-BenchRows -Rows $category.Value -Phase 'single_stream'
    }
  }
}

function Hide-Json($Value, $Counts, [int]$Depth = 1, [string]$Key = '') {
  if ($Value -is [pscustomobject] -or $Value -is [array]) {
    if ($Depth -gt $policy.betterbench.max_depth) { throw 'BetterBench exceeds its JSON depth limit.' }
  }
  if ($Value -is [pscustomobject]) {
    $clean = [ordered]@{}
    foreach ($prop in $Value.PSObject.Properties) {
      if ($prop.Name.IndexOf([char]0) -ge 0) { throw 'BetterBench contains a decoded NUL.' }
      if (-not (Test-StringBound $prop.Name $policy.betterbench.max_metadata_string_chars)) {
        throw 'BetterBench exceeds its metadata string limit.'
      }
      $item = Hide-Json $prop.Value $Counts ($Depth + 1) $prop.Name
      $private = $null
      foreach ($kind in $names.Keys) {
        if ($prop.Name -match ('^(?:' + $names[$kind] + ')$')) { $private = $kind; break }
      }
      if ($Key -eq 'env' -and $prop.Name -eq 'host') { $private = 'private_setting' }
      if ($private -and $null -ne $item) { Add-Removal $Counts $private; $item = $marker }
      $clean[$prop.Name] = $item
    }
    return $clean
  }
  if ($Value -is [array]) {
    $clean = [Collections.Generic.List[object]]::new($Value.Count)
    foreach ($item in $Value) { $clean.Add((Hide-Json $item $Counts ($Depth + 1))) }
    return ,$clean.ToArray()
  }
  if ($Value -is [datetime]) { return $Value.ToString('o') }
  if ($Value -is [string]) {
    if ($Value.IndexOf([char]0) -ge 0) { throw 'BetterBench contains a decoded NUL.' }
    if (-not (Test-StringBound $Value $policy.betterbench.max_metadata_string_chars)) {
      throw 'BetterBench exceeds its metadata string limit.'
    }
    if (-not $KeepPromptText -and $Key -eq 'error' -and $Value -match '^(HTTP [0-9]{3}:)[ \t]*[\s\S]+$') {
      Add-Removal $Counts 'betterbench_response_body'
      return $Matches[1] + ' ' + $marker
    }
    return Hide-Text $Value $Counts
  }
  if ($Value -is [double] -and ([double]::IsInfinity($Value) -or [double]::IsNaN($Value))) {
    throw 'BetterBench contains a non-finite JSON number.'
  }
  return $Value
}

function Get-EnvironmentSummary([string]$LogText) {
  $summary = [ordered]@{
    brilliance_version = 'unknown'
    resolved_settings = 'unknown'
    gpu = 'unknown'
    ram_gib = 'unknown'
    windows_build = 'unknown'
  }
  if ($LogText -match '(?im)\bBrilliance(?:[-/v ]+)([0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9.-]+)?)\b') {
    $summary.brilliance_version = $Matches[1]
  }
  $lines = [regex]::Matches($LogText, '(?im)\.ya?ml:[ \t]+((?:server host|model|kernels|device host:)[ \t]+[^\r\n]{1,2020})\r?$')
  if ($lines.Count) {
    $summary.resolved_settings = @($lines | Select-Object -First 64 | ForEach-Object { $_.Groups[1].Value })
  }
  # Local CIM calls only. Unsupported queries leave the individual fields unknown.
  try {
    $cards = @(Get-CimInstance Win32_VideoController -OperationTimeoutSec 4 | Select-Object -First 64)
    if ($cards.Count) {
      $summary.gpu = @(foreach ($card in $cards) {
        [ordered]@{
          name = if ($card.Name -and $card.Name.Length -le 256) { $card.Name } else { 'unknown' }
          driver = if ($card.DriverVersion -and $card.DriverVersion.Length -le 128) { $card.DriverVersion } else { 'unknown' }
        }
      })
    }
  } catch { }
  try {
    $ram = (Get-CimInstance Win32_ComputerSystem -OperationTimeoutSec 4).TotalPhysicalMemory
    if ($ram -gt 0) { $summary.ram_gib = [math]::Round($ram / 1GB, 2) }
  } catch { }
  try {
    $os = Get-CimInstance Win32_OperatingSystem -OperationTimeoutSec 4
    if ($os.BuildNumber) {
      $summary.windows_build = [string]$os.BuildNumber
      $revision = Get-ItemPropertyValue -LiteralPath 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion' -Name UBR
      $summary.windows_build += ".$revision"
    }
  } catch { }
  return $summary
}

function Get-ReportBytes($Value, [int]$Depth = 12) {
  $json = ConvertTo-Json -InputObject $Value -Depth $Depth
  return ,$utf8.GetBytes($json + "`n")
}

function Get-ExistingFiles([string]$Dest) {
  $existing = @([IO.Directory]::EnumerateFileSystemEntries($Dest))
  if (-not $existing.Count) { return }
  $path = Get-LocalPath (Join-Path $Dest 'manifest.json') 'Existing manifest'
  $previous = Read-Json (Read-Text (Read-Bytes $path 1MB 'Existing manifest') 'Existing manifest') 'Existing manifest'
  if ($previous.manifest_version -ne 1) { throw 'Choose a new output directory for this report.' }
  $allowed = @('manifest.json','report.json','support-report.zip') + @($previous.files | ForEach-Object { $_.name })
  foreach ($entry in $existing) {
    $name = [IO.Path]::GetFileName($entry)
    if ($name -notin $allowed -or -not [IO.File]::Exists($entry) -or
        ([IO.File]::GetAttributes($entry) -band [IO.FileAttributes]::ReparsePoint)) {
      throw 'The output directory contains other files. Choose a new output directory.'
    }
  }
  return $existing
}

function Publish-Report([string]$Stage, [string]$Dest) {
  if (-not [IO.Directory]::Exists($Dest)) {
    [IO.Directory]::Move($Stage, $Dest)
    return
  }
  Write-Warning 'The output directory already exists. Replacing it would overwrite a previous report.'
  if (-not $Force) { throw 'Use a new output directory or explicitly pass -Force to replace a prior report.' }
  $priorFiles = @(Get-ExistingFiles $Dest)
  $backup = $Stage + '.previous'
  [IO.Directory]::Move($Dest, $backup)
  try {
    [IO.Directory]::Move($Stage, $Dest)
  } catch {
    if (-not [IO.Directory]::Exists($Dest)) { [IO.Directory]::Move($backup, $Dest) }
    else { Write-Warning "The previous report was retained at $backup." }
    throw
  }
  try {
    foreach ($old in $priorFiles) { [IO.File]::Delete((Join-Path $backup ([IO.Path]::GetFileName($old)))) }
    [IO.Directory]::Delete($backup)
  } catch { Write-Warning "The previous report could not be fully cleaned up at $backup." }
}

function New-SupportReport {
  $inputs = [ordered]@{ server_log = $Log; profile = $Profile; betterbench = $BetterBench }
  if (-not ($Log -or $Profile -or $BetterBench)) { throw 'Supply at least one of -Log, -Profile or -BetterBench.' }
  $dest = (Get-LocalPath $OutputDirectory 'Output directory').TrimEnd('\')
  $parent = [IO.Path]::GetDirectoryName($dest)
  if (-not $parent) { throw 'Choose an output directory below the root of a local drive.' }
  if ([IO.File]::Exists($dest)) { throw 'The output directory is an existing file.' }

  # Read and validate every input before creating any output.
  $logText = ''
  $artifacts = [Collections.Generic.List[object]]::new()
  $files = [Collections.Generic.List[object]]::new()
  $contents = [ordered]@{}
  $canUpload = $true
  foreach ($kind in $inputs.Keys) {
    if (-not $inputs[$kind]) { continue }
    $path = Get-LocalPath $inputs[$kind] $kind
    if ($path.StartsWith(($dest + '\'), [StringComparison]::OrdinalIgnoreCase)) {
      throw 'An input is in the output directory. Choose a different output directory.'
    }
    $limit = $policy.artifacts.$kind
    $name = [IO.Path]::GetFileName($path)
    if ($kind -eq 'betterbench') {
      if ($name -ine $limit.name) { throw 'BetterBench input must be named results.json.' }
    } elseif ([IO.Path]::GetExtension($name) -notin $limit.extensions) {
      throw "$kind must have one of these extensions: $($limit.extensions -join ', ')."
    }
    $counts = [ordered]@{}
    $raw = Read-Text (Read-Bytes $path $limit.max_bytes $kind) $kind
    if ($kind -eq 'betterbench') {
      $bench = Read-Json $raw 'BetterBench results.json'
      Assert-BetterBench $bench
      $redacted = (ConvertTo-Json -InputObject (Hide-Json $bench $counts) -Depth 42 -Compress) + "`n"
      $name = 'results.json'
    } else {
      $redacted = Hide-Text $raw $counts -Yaml:($kind -eq 'profile') -LogText:($kind -eq 'server_log')
      if ($kind -eq 'server_log') { $logText = $redacted }
      # Preserve the chosen basename, masking recognized private fragments.
      $name = (Hide-Text ([IO.Path]::GetFileNameWithoutExtension($name)) $counts) +
              [IO.Path]::GetExtension($name)
    }
    try { $bytes = $utf8.GetBytes($redacted) }
    catch { throw "$kind contains invalid Unicode." }
    if ($bytes.Length -ge $policy.max_github_attachment_bytes) { throw "The redacted $kind exceeds the GitHub attachment limit." }
    if ($bytes.Length -gt $limit.max_bytes) { $canUpload = $false }
    $contents[$name] = $bytes
    $artifacts.Add([ordered]@{ kind = $kind; content = $redacted })
    $files.Add([ordered]@{
      kind = $kind; name = $name; size_bytes = $bytes.Length; sha256 = Get-Sha256 $bytes; redactions = $counts
    })
  }
  $environment = Get-EnvironmentSummary $logText
  $consent = [ordered]@{ policy_version = $policy.policy_version; include_conversation = [bool]$KeepPromptText }
  $report = [ordered]@{
    schema_version = $policy.schema_version; consent = $consent; environment = $environment
    artifacts = $artifacts.ToArray()
  }
  if ($Issue) { $report.issue_number = $Issue }
  $manifest = [ordered]@{
    manifest_version = 1; issue_number = if ($Issue) { $Issue } else { $null }
    include_conversation = [bool]$KeepPromptText; environment = $environment
    files = $files.ToArray(); upload_sha256 = $null
  }
  if ($canUpload) {
    $reportBytes = Get-ReportBytes $report
    if ($reportBytes.Length -le $policy.max_envelope_bytes) {
      $manifest.upload_sha256 = Get-Sha256 $reportBytes
      $contents['report.json'] = $reportBytes
    }
  }
  if (-not $manifest.upload_sha256) {
    Write-Warning 'The prepared files fit individual GitHub attachments but exceed the private upload limits.'
  }
  $manifestBytes = Get-ReportBytes $manifest
  $contents['manifest.json'] = $manifestBytes

  [void][IO.Directory]::CreateDirectory($parent)
  $stage = Join-Path $parent ('.brilliance-support-' + [Guid]::NewGuid().ToString('N'))
  [void][IO.Directory]::CreateDirectory($stage)
  try {
    foreach ($name in $contents.Keys) {
      [IO.File]::WriteAllBytes((Join-Path $stage $name), $contents[$name])
    }
    if ($Zip) {
      Add-Type -AssemblyName System.IO.Compression.FileSystem
      $zipPath = Join-Path $stage 'support-report.zip'
      $archive = [IO.Compression.ZipFile]::Open($zipPath, 'Create')
      try {
        foreach ($name in @($files | ForEach-Object { $_.name }) + @('manifest.json')) {
          [void][IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, (Join-Path $stage $name), $name)
        }
      } finally { $archive.Dispose() }
      if ([IO.FileInfo]::new($zipPath).Length -ge $policy.max_github_attachment_bytes) {
        [IO.File]::Delete($zipPath)
        Write-Warning 'The ZIP exceeds the GitHub attachment limit. Attach the reviewed files individually.'
      }
    }
    Publish-Report $stage $dest
  } finally {
    if ([IO.Directory]::Exists($stage)) {
      foreach ($entry in [IO.Directory]::EnumerateFiles($stage)) { [IO.File]::Delete($entry) }
      [IO.Directory]::Delete($stage)
    }
  }
  Write-Host "Prepared files in $dest"
  Write-Host 'Review the files before sharing. Use the redacted copies and manifest.json for GitHub attachments.'
  Write-Output ($utf8.GetString($manifestBytes).TrimEnd())
}

function Get-Expiry([string]$Value, [string]$Label) {
  $expiry = [DateTimeOffset]::MinValue
  if ($Value -notmatch '^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,7})?(?:Z|[+-]\d{2}:\d{2})$' -or
      -not [DateTimeOffset]::TryParse($Value, [Globalization.CultureInfo]::InvariantCulture,
                                    [Globalization.DateTimeStyles]::None, [ref]$expiry)) {
    throw "$Label has an invalid expiry timestamp."
  }
  return $expiry
}

function Read-Expiry($Object, [string]$Label) {
  # PowerShell versions with automatic JSON date parsing return a DateTime here.
  if ($Object.expires_at -is [datetime]) { return [DateTimeOffset]$Object.expires_at }
  return Get-Expiry $Object.expires_at $Label
}

function Get-Endpoint {
  $base = $env:BRILLIANCE_SUPPORT_ENDPOINT
  if (-not $base) { return $null }
  $uri = $null
  if (-not [Uri]::TryCreate($base, [UriKind]::Absolute, [ref]$uri) -or
      ($uri.Scheme -ne 'https' -and -not ($uri.Scheme -eq 'http' -and $uri.IsLoopback)) -or
      $uri.UserInfo -or $uri.Query -or $uri.Fragment) {
    throw 'BRILLIANCE_SUPPORT_ENDPOINT must be an HTTPS base URL or an HTTP loopback base URL.'
  }
  return [Uri]::new($uri.AbsoluteUri.TrimEnd('/') + '/reports')
}

function Stop-UnavailableUpload([string]$Directory) {
  [Console]::Error.WriteLine("Private upload isn't available yet; attach the prepared files to your GitHub issue instead. Prepared folder ""$Directory"".")
  exit 1
}

function Test-ServiceUnreachable([Exception]$ErrorCause) {
  # .NET Framework wraps connection failures in WebException. Modern .NET
  # usually exposes a socket error, with a separate name-resolution category.
  for ($cause = $ErrorCause; $cause; $cause = $cause.InnerException) {
    if ($cause -is [Net.WebException] -and $cause.Status -in 'NameResolutionFailure','ProxyNameResolutionFailure','ConnectFailure') {
      return $true
    }
    if ($cause -is [Net.Sockets.SocketException] -and
        $cause.SocketErrorCode -in 'HostNotFound','NoData','TryAgain','ConnectionRefused','NetworkUnreachable','HostUnreachable','AddressNotAvailable') {
      return $true
    }
    if ($cause.PSObject.Properties['HttpRequestError'] -and $cause.HttpRequestError -eq 'NameResolutionError') {
      return $true
    }
  }
  return $false
}

function Send-ExactReport([Uri]$Endpoint, [string]$Token, [byte[]]$Bytes) {
  Add-Type -AssemblyName System.Net.Http
  $handler = [Net.Http.HttpClientHandler]::new()
  $handler.AllowAutoRedirect = $false
  if ($Endpoint.IsLoopback) { $handler.UseProxy = $false }
  $client = [Net.Http.HttpClient]::new($handler)
  $client.Timeout = [TimeSpan]::FromSeconds(60)
  $client.MaxResponseContentBufferSize = 65536
  $content = $null
  try {
    $client.DefaultRequestHeaders.Authorization = [Net.Http.Headers.AuthenticationHeaderValue]::new('Bearer', $Token)
    $content = [Net.Http.ByteArrayContent]::new($Bytes)
    $content.Headers.ContentType = [Net.Http.Headers.MediaTypeHeaderValue]::Parse('application/json; charset=utf-8')
    try { $response = $client.PostAsync($Endpoint, $content).GetAwaiter().GetResult() }
    catch {
      if (Test-ServiceUnreachable $_.Exception) { return $null }
      throw 'The upload result is unknown. Retry with the same ticket and unchanged prepared files before the ticket expires.'
    }
    try {
      $status = [int]$response.StatusCode
      Write-Verbose "Support service returned HTTP $status."
      if ($status -in 404,503 -or $response.Content.Headers.ContentType.MediaType -ne 'application/json') {
        return $null
      }
      try { $value = Read-Json ($response.Content.ReadAsStringAsync().GetAwaiter().GetResult()) 'Support service response' }
      catch { return $null }
      switch ($status) {
        { $_ -in 200,201 } {
          if ($value.receipt -isnot [string] -or $value.receipt -cnotmatch '^[a-f0-9]{32}$') {
            throw 'The service returned an invalid receipt. Retry with the same ticket and unchanged report.'
          }
          [void](Read-Expiry $value 'Support service receipt')
          return [ordered]@{ receipt = $value.receipt; expires_at = $value.expires_at }
        }
        400 { throw 'HTTP 400. The service refused the report. Prepare the files again and review them.' }
        401 { throw 'HTTP 401. The ticket is invalid or expired. Get a new ticket from the support site.' }
        409 { throw 'HTTP 409. This ticket was used for different report bytes. Use the original report or get a new ticket.' }
        410 { throw 'HTTP 410. This ticket belongs to a removed report. Get a new ticket to submit another report.' }
        413 { throw 'HTTP 413. The service refused the report size. Prepare a smaller report or attach the files to GitHub.' }
        429 {
          $retry = $response.Headers.RetryAfter
          $when = if ($retry) { " Retry-After: $retry." } else { '' }
          throw ("HTTP 429. The service is rate-limiting uploads.$when Retry the unchanged report if the ticket is still valid.")
        }
        default { throw "HTTP $status. Upload was not confirmed. Keep the ticket and report. Attach reviewed files to GitHub if needed: $($policy.github_bug_form)" }
      }
    } finally { $response.Dispose() }
  } finally {
    if ($content) { $content.Dispose() }
    $client.Dispose()
  }
}

function Send-SupportReport {
  $path = Get-LocalPath $PreparedReport 'Prepared report'
  $directory = [IO.Path]::GetDirectoryName($path)
  if ([IO.Path]::GetFileName($path) -ine 'report.json') { throw 'Select the prepared report.json.' }
  $endpoint = Get-Endpoint
  if (-not $endpoint) { Stop-UnavailableUpload $directory }
  $ticketPath = Get-LocalPath $TicketFile 'Ticket file'
  $manifestPath = Get-LocalPath (Join-Path $directory 'manifest.json') 'Manifest'
  $receiptPath = Get-LocalPath (Join-Path $directory 'receipt.json') 'Receipt'
  if ($ticketPath.StartsWith(($directory + '\'), [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Keep the private ticket file outside the prepared report directory.'
  }
  $manifestText = Read-Text (Read-Bytes $manifestPath 1MB 'Manifest') 'Manifest' -NoBom
  $manifest = Read-Json $manifestText 'Manifest'
  $bytes = Read-Bytes $path $policy.max_envelope_bytes 'Prepared report'
  if ($manifest.manifest_version -ne 1 -or (Get-Sha256 $bytes) -cne $manifest.upload_sha256) {
    throw 'The prepared report differs from its manifest. Prepare and review it again.'
  }
  $envelope = Read-Json (Read-Text $bytes 'Prepared report' -NoBom) 'Prepared report'
  if ($envelope.schema_version -ne $policy.schema_version -or $envelope.consent.policy_version -cne $policy.policy_version -or
      $envelope.consent.include_conversation -isnot [bool] -or $envelope.consent.include_conversation -ne $manifest.include_conversation -or
      $envelope.issue_number -ne $manifest.issue_number -or
      (ConvertTo-Json $envelope.environment -Depth 8 -Compress) -cne (ConvertTo-Json $manifest.environment -Depth 8 -Compress) -or
      $envelope.artifacts.Count -lt 1 -or $envelope.artifacts.Count -gt 3 -or $manifest.files.Count -ne $envelope.artifacts.Count) {
    throw 'The manifest and prepared report disagree. Prepare and review the files again.'
  }
  $seen = @{}
  foreach ($file in $manifest.files) {
    if ($file.kind -notin $policy.artifacts.PSObject.Properties.Name -or $seen.ContainsKey($file.kind) -or
        $file.name -notmatch '^[^\\/:*?"<>|\x00-\x1f]+$' -or $file.name -in '.','..','manifest.json','report.json','receipt.json') {
      throw 'The manifest lists an invalid attachment. Prepare the report again.'
    }
    $seen[$file.kind] = $true
    $match = @($envelope.artifacts | Where-Object { $_.kind -ceq $file.kind })
    $reviewPath = Get-LocalPath (Join-Path $directory $file.name) 'Reviewed attachment'
    $copy = Read-Bytes $reviewPath $policy.artifacts.($file.kind).max_bytes 'Reviewed attachment'
    if ($match.Count -ne 1 -or $match[0].content -isnot [string] -or
        $copy.Length -ne $file.size_bytes -or (Get-Sha256 $copy) -cne $file.sha256 -or
        (Get-Sha256 ($utf8.GetBytes($match[0].content))) -cne $file.sha256) {
      throw 'A reviewed attachment differs from the manifest or report. Prepare and review it again.'
    }
  }
  $ticketBytes = Read-Bytes $ticketPath 16384 'Ticket file'
  $ticket = Read-Json (Read-Text $ticketBytes 'Ticket file' -NoBom) 'Ticket file'
  if ($ticket.ticket -isnot [string] -or $ticket.ticket -cnotmatch '^[A-Za-z0-9._~-]{1,8192}$') {
    throw 'The ticket file has an invalid ticket.'
  }
  if ((Read-Expiry $ticket 'Ticket file') -le [DateTimeOffset]::UtcNow) { throw 'The ticket has expired. Get a new ticket from the support site.' }
  if (-not $ConfirmUpload) {
    Write-Host "Reviewed report destination $endpoint"
    Write-Host "Include reviewed prompt and response excerpts: $($manifest.include_conversation)"
    Write-Host $manifestText
    Write-Host $policy.consent_text
    if ((Read-Host 'Type YES to confirm and send') -cne 'YES') { throw 'Upload cancelled.' }
  }
  if ((Read-Expiry $ticket 'Ticket file') -le [DateTimeOffset]::UtcNow) { throw 'The ticket expired before upload. Get a new ticket.' }

  $receipt = Send-ExactReport $endpoint $ticket.ticket $bytes
  if (-not $receipt) { Stop-UnavailableUpload $directory }
  $receiptBytes = Get-ReportBytes $receipt
  try {
    if ([IO.File]::Exists($receiptPath)) {
      if ((Get-Sha256 (Read-Bytes $receiptPath 16384 'Saved receipt')) -cne (Get-Sha256 $receiptBytes)) {
        throw 'A different receipt already exists.'
      }
    } else {
      $temp = Join-Path $directory ('.receipt-' + [Guid]::NewGuid().ToString('N'))
      try {
        [IO.File]::WriteAllBytes($temp, $receiptBytes)
        [IO.File]::Move($temp, $receiptPath)
      } finally { if ([IO.File]::Exists($temp)) { [IO.File]::Delete($temp) } }
    }
  } catch {
    Write-Output ($utf8.GetString($receiptBytes).TrimEnd())
    throw 'The service issued this receipt, but it could not be saved locally. The ticket was retained.'
  }
  Write-Output ($utf8.GetString($receiptBytes).TrimEnd())
  try {
    [void](Get-LocalPath $ticketPath 'Ticket file')
    if ((Get-Sha256 (Read-Bytes $ticketPath 16384 'Ticket file')) -cne (Get-Sha256 $ticketBytes)) {
      throw 'The ticket file changed.'
    }
    [IO.File]::Delete($ticketPath)
  } catch { Write-Warning 'The receipt is saved, but the ticket file could not be removed.' }
}

if ($PSCmdlet.ParameterSetName -eq 'Upload') { Send-SupportReport }
else { New-SupportReport }
