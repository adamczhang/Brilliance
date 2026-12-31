# Release callers use only the checked-in lock. A schema change needs a reviewed reader.
function Assert-InputNames([string[]]$Expected, [string[]]$Found, [string]$Label) {
  if (!$Found -or $Found.Count -ne $Expected.Count) { throw "Wrong $Label file set" }
  foreach ($name in $Expected) {
    if ([Array]::IndexOf($Found, $name) -lt 0) { throw "Wrong $Label file set: missing $name" }
  }
}

function Assert-ReleaseLock($Lock) {
  if ($Lock -isnot [pscustomobject] -or ($Lock.schema -isnot [long] -and $Lock.schema -isnot [int]) -or
      $Lock.schema -ne 1 -or $Lock.approved -isnot [bool] -or !$Lock.approved) {
    throw 'Unapproved packaging lock. For local development only, pass -DeveloperInputs.'
  }
  Assert-InputNames @('schema','approved','msvc','redist','crt','dlls','webview_version','nupkg_sha256','sdk') @($Lock.PSObject.Properties.Name) 'lock'
  foreach ($key in 'msvc','redist','crt','webview_version','nupkg_sha256') {
    if ($Lock.$key -isnot [string]) { throw "Invalid lock field $key" }
  }
  if ($Lock.msvc -cnotmatch '\A14\.[0-9]+\.[0-9]+\z' -or $Lock.redist -cnotmatch '\A14\.[0-9]+\.[0-9]+\z' -or
      $Lock.crt -cnotmatch '\AMicrosoft\.VC[0-9]+\.CRT\z' -or $Lock.webview_version -cne '1.0.2903.40' -or
      $Lock.nupkg_sha256 -cnotmatch '\A[a-f0-9]{64}\z') { throw 'Invalid packaging lock' }
  Assert-InputNames @('concrt140.dll','msvcp140.dll','msvcp140_1.dll','msvcp140_2.dll',
    'msvcp140_atomic_wait.dll','msvcp140_codecvt_ids.dll','vccorlib140.dll','vcruntime140.dll',
    'vcruntime140_1.dll','vcruntime140_threads.dll') @($Lock.dlls.PSObject.Properties.Name) 'CRT lock'
  Assert-InputNames @('LICENSE.txt','NOTICE.txt','build/native/x64/WebView2Loader.dll',
    'build/native/include/WebView2.h','build/native/include/WebView2EnvironmentOptions.h') @($Lock.sdk.PSObject.Properties.Name) 'SDK lock'
  foreach ($map in $Lock.dlls, $Lock.sdk) {
    foreach ($pin in $map.PSObject.Properties) {
      if ($pin.Value -isnot [string] -or $pin.Value -cnotmatch '\A[a-f0-9]{64}\z') { throw "Invalid pin $($pin.Name)" }
    }
  }
}

function Read-ReleaseLock {
  $lock = [IO.File]::ReadAllText((Join-Path $PSScriptRoot 'package-inputs.json')) | ConvertFrom-Json -ErrorAction Stop
  Assert-ReleaseLock $lock
  return $lock
}

function Get-DirectInputPath([string]$Path) {
  # Resolve relative paths in the caller's PowerShell location, even after Set-Location.
  $full = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path)
  if ($full -notmatch '\A[A-Za-z]:\\' -or $full.Substring(2).Contains(':')) { throw "Invalid packaging path $Path" }
  for ($part = $full; $part; $part = [IO.Path]::GetDirectoryName($part)) {
    if ([IO.File]::GetAttributes($part) -band [IO.FileAttributes]::ReparsePoint) { throw "Redirected packaging input $Path" }
  }
  return $full
}

function Open-PinnedFile([string]$Path, [string]$Expected) {
  $full = Get-DirectInputPath $Path
  $stream = [IO.File]::Open($full, 'Open', 'Read', 'Read')
  try {
    $sha = [Security.Cryptography.SHA256]::Create()
    try { $digest = [BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-', '').ToLowerInvariant() }
    finally { $sha.Dispose() }
    if ($Expected -cnotmatch '\A[a-f0-9]{64}\z' -or $digest -cne $Expected) { throw "Input mismatch $Path" }
    $stream.Position = 0
    return $stream
  } catch { $stream.Dispose(); throw }
}

function Assert-PinnedFile([string]$Path, [string]$Expected) {
  (Open-PinnedFile $Path $Expected).Dispose()
}

function Copy-PinnedFile([string]$Source, [string]$Destination, [string]$Expected) {
  $stream = Open-PinnedFile $Source $Expected
  try {
    $null = Get-DirectInputPath ([IO.Path]::GetDirectoryName($Destination))
    $output = [IO.File]::Open($Destination, 'CreateNew', 'Write', 'None')
    try { $stream.CopyTo($output) } finally { $output.Dispose() }
  } finally { $stream.Dispose() }
  Assert-PinnedFile $Destination $Expected
}

function Resolve-ReleaseCrt($Tool, $Lock) {
  if ($Tool.msvc_toolset -isnot [string] -or $Tool.msvc_toolset -cne $Lock.msvc -or
      $Tool.vs_path -isnot [string] -or $Tool.vs_path -notmatch '\A[A-Za-z]:\\' -or
      $Tool.vcvars -isnot [string] -or $Tool.vcvars -ine (Join-Path $Tool.vs_path 'VC\Auxiliary\Build\vcvars64.bat')) {
    throw 'Wrong MSVC toolchain'
  }
  $null = Get-DirectInputPath $Tool.vcvars
  $dir = Get-DirectInputPath (Join-Path $Tool.vs_path "VC\Redist\MSVC\$($Lock.redist)\x64\$($Lock.crt)")
  $names = @($Lock.dlls.PSObject.Properties.Name)
  $found = @(Get-ChildItem -LiteralPath $dir -Force -ErrorAction Stop | Where-Object Name -Like '*.dll' | ForEach-Object Name)
  Assert-InputNames $names $found 'CRT'
  foreach ($name in $names) { Assert-PinnedFile (Join-Path $dir $name) $Lock.dlls.$name }
  return $dir
}

function Assert-ReleaseSdk([string]$Root, $Lock, $Handles) {
  # When compiling, acquire the deny-write/delete handles before validation and
  # keep them in the caller's list until the compiler and loader copy finish.
  foreach ($file in $Lock.sdk.PSObject.Properties) {
    $stream = Open-PinnedFile (Join-Path $Root $file.Name) $file.Value
    if ($null -eq $Handles) { $stream.Dispose() } else { $Handles.Add($stream) }
  }
  $include = Join-Path $Root 'build/native/include'
  $entries = @(Get-ChildItem -LiteralPath $include -Force -ErrorAction Stop | ForEach-Object Name)
  Assert-InputNames @('WebView2.h','WebView2EnvironmentOptions.h') $entries 'WebView2 include'
}

function Expand-ReleaseSdk([IO.Stream]$Archive, [string]$Parent, $Lock) {
  # Never unpack arbitrary entry names or merge with a previous extraction.
  Add-Type -AssemblyName System.IO.Compression
  $parentDir = Get-DirectInputPath $Parent
  $root = Join-Path $parentDir ("wv-" + [guid]::NewGuid().ToString('N'))
  New-Item -ItemType Directory -Path $root -ErrorAction Stop | Out-Null
  $zip = [IO.Compression.ZipArchive]::new($Archive, [IO.Compression.ZipArchiveMode]::Read, $true)
  try {
    foreach ($file in $Lock.sdk.PSObject.Properties) {
      $entry = $zip.GetEntry($file.Name)
      if (!$entry) { throw "Missing WebView2 archive member $($file.Name)" }
      $target = Join-Path $root $file.Name
      $parentPath = [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($target)).FullName
      $null = Get-DirectInputPath $parentPath
      $source = $entry.Open()
      try {
        $dest = [IO.File]::Open($target, 'CreateNew', 'Write', 'None')
        try { $source.CopyTo($dest) } finally { $dest.Dispose() }
      } finally { $source.Dispose() }
    }
  } finally { $zip.Dispose() }
  Assert-ReleaseSdk $root $Lock
  return $root
}

function Get-StagedSdkPins($Lock) {
  return [ordered]@{
    'bin/WebView2Loader.dll' = $Lock.sdk.'build/native/x64/WebView2Loader.dll'
    'share/doc/radiance/third_party/WebView2.LICENSE.txt' = $Lock.sdk.'LICENSE.txt'
    'share/doc/radiance/third_party/WebView2.NOTICE.txt' = $Lock.sdk.'NOTICE.txt'
  }
}

function Assert-StagedSdk([string]$Stage, $Lock) {
  foreach ($file in (Get-StagedSdkPins $Lock).GetEnumerator()) {
    Assert-PinnedFile (Join-Path $Stage $file.Key) $file.Value
  }
}

function Assert-StagedCrt([string]$Stage, $Lock, [switch]$Standalone) {
  $bin = Join-Path $Stage 'bin'
  $names = if ($Standalone) { 'msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll' }
           else { $Lock.dlls.PSObject.Properties.Name }
  $found = @(Get-ChildItem -LiteralPath $bin -Force -ErrorAction Stop |
    Where-Object Name -Match '^(msvcp|vcruntime|concrt|vccorlib)\d.*\.dll$' | ForEach-Object Name)
  Assert-InputNames $names $found 'staged CRT'
  foreach ($name in $names) { Assert-PinnedFile (Join-Path $bin $name) $Lock.dlls.$name }
}

function Get-VerifiedInputs($Lock, [bool]$Server) {
  $verified = [ordered]@{ msvc=$Lock.msvc; redist=$Lock.redist; crt=$Lock.crt; dlls=$Lock.dlls }
  if (!$Server) {
    $verified['webview_version'] = $Lock.webview_version
    $verified['sdk'] = $Lock.sdk
    $verified['expected_nupkg_sha256'] = $Lock.nupkg_sha256
  }
  return $verified
}

function Assert-ReleasePackageInputs($Manifest, [string]$Edition, [string]$Stage, $Lock = (Read-ReleaseLock)) {
  Assert-ReleaseLock $Lock
  if ($Edition -cnotin 'full','server' -or $Manifest.edition -isnot [string] -or $Manifest.edition -cne $Edition -or
      $Manifest.PSObject.Properties['developer_inputs'] -or !$Manifest.PSObject.Properties['verified_inputs'] -or
      $Manifest.toolchain.msvc -isnot [string] -or $Manifest.toolchain.msvc -cne $Lock.msvc) {
    throw 'Unpinned release package'
  }
  $server = $Edition -ceq 'server'
  $expected = Get-VerifiedInputs $Lock $server
  $actual = $Manifest.verified_inputs
  Assert-InputNames @($expected.Keys) @($actual.PSObject.Properties.Name) 'verified inputs'
  foreach ($key in $expected.Keys) {
    if ($key -in 'dlls','sdk') {
      Assert-InputNames @($expected[$key].PSObject.Properties.Name) @($actual.$key.PSObject.Properties.Name) $key
      foreach ($pin in $expected[$key].PSObject.Properties) {
        $value = $actual.$key.($pin.Name)
        if ($value -isnot [string] -or $value -cne $pin.Value) { throw "Invalid pin $($pin.Name)" }
      }
    } elseif ($actual.$key -isnot [string] -or $actual.$key -cne $expected[$key]) { throw "Invalid pin $key" }
  }
  $staged = if ($server) { [ordered]@{} } else { Get-StagedSdkPins $Lock }
  foreach ($dll in $Lock.dlls.PSObject.Properties) { $staged["bin/$($dll.Name)"] = $dll.Value }
  foreach ($file in $staged.GetEnumerator()) {
    $field = $Manifest.files.PSObject.Properties[$file.Key]
    if (!$field -or $field.Name -cne $file.Key -or $field.Value -isnot [string] -or $field.Value -cne $file.Value) {
      throw "Invalid staged identity $($file.Key)"
    }
  }
  Assert-StagedCrt $Stage $Lock
  if (!$server) { Assert-StagedSdk $Stage $Lock }
}
