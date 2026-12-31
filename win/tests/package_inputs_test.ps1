#Requires -Version 5.1
param([Parameter(Mandatory)][string]$Scratch)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$win = Split-Path -Parent $PSScriptRoot
. (Join-Path $win 'package-inputs.ps1')
$Scratch = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Scratch)
$root = Join-Path $Scratch ([guid]::NewGuid().ToString('N'))
function Write-Fixture([string]$Path, [string]$Text) {
  [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($Path)) | Out-Null
  [IO.File]::WriteAllText($Path, $Text)
}
function Assert-Refused([scriptblock]$Action, [string]$Reason) {
  try { & $Action | Out-Null }
  catch {
    if ($_.Exception.Message -notmatch $Reason) { throw }
    return
  }
  throw "Expected refusal: $Reason"
}
function Assert-ReadHeld([string]$Path) {
  try { $writer = [IO.File]::Open($Path, 'Open', 'Write', 'ReadWrite') }
  catch [IO.IOException] { return }
  $writer.Dispose()
  throw "Write access granted while reading $Path"
}

# Use only the schema and names from source. All hashes below are for inert fixtures.
$lock = [IO.File]::ReadAllText((Join-Path $win 'package-inputs.json')) | ConvertFrom-Json
$lock.approved = $false
Assert-Refused { Assert-ReleaseLock $lock } '^Unapproved packaging lock'
$lock.approved = 'true'
Assert-Refused { Assert-ReleaseLock $lock } '^Unapproved packaging lock'
$lock.msvc = $lock.redist = '14.00.00000'
$crt = Join-Path $root "VC/Redist/MSVC/$($lock.redist)/x64/$($lock.crt)"
$tool = @{vs_path=$root; msvc_toolset=$lock.msvc; vcvars=(Join-Path $root 'VC/Auxiliary/Build/vcvars64.bat')}
Write-Fixture $tool.vcvars 'fixture'
Write-Fixture (Join-Path $root 'VC/Redist/MSVC/99/x64/Microsoft.VC000.CRT/other.dll') 'other'
Write-Fixture (Join-Path $root "VC/Redist/MSVC/$($lock.redist)/x64/Microsoft.VC000.CRT/other.dll") 'other'
foreach ($pin in $lock.dlls.PSObject.Properties) {
  $path = Join-Path $crt $pin.Name
  Write-Fixture $path $pin.Name
  $pin.Value = (Get-FileHash -LiteralPath $path).Hash.ToLowerInvariant()
}
if ((Resolve-ReleaseCrt $tool $lock) -ne $crt) { throw 'Wrong CRT selected' }
$tool.msvc_toolset = '99'
Assert-Refused { Resolve-ReleaseCrt $tool $lock } '^Wrong MSVC toolchain'
$tool.msvc_toolset = $lock.msvc
$extra = Join-Path $crt 'unknown.dll'
Write-Fixture $extra 'extra'
Assert-Refused { Resolve-ReleaseCrt $tool $lock } '^Wrong CRT file set'
[IO.File]::Delete($extra)
$file = Join-Path $crt 'msvcp140.dll'
[IO.File]::Delete($file)
Assert-Refused { Resolve-ReleaseCrt $tool $lock } '^Wrong CRT file set'
Write-Fixture (Join-Path $crt 'MSVCP140.DLL') 'msvcp140.dll'
Assert-Refused { Resolve-ReleaseCrt $tool $lock } '^Wrong CRT file set'
[IO.File]::Delete((Join-Path $crt 'MSVCP140.DLL'))
Write-Fixture $file 'changed'
Assert-Refused { Resolve-ReleaseCrt $tool $lock } '^Input mismatch'
Write-Fixture $file 'msvcp140.dll'

# A Server stage needs no SDK tree. Construct it before any WebView2 files exist.
$stage = Join-Path $root 'stage [literal]'
$bin = [IO.Directory]::CreateDirectory((Join-Path $stage 'bin')).FullName
$files = [ordered]@{}
foreach ($pin in $lock.dlls.PSObject.Properties) {
  Copy-PinnedFile (Join-Path $crt $pin.Name) (Join-Path $bin $pin.Name) $pin.Value
  $files["bin/$($pin.Name)"] = $pin.Value
}
Assert-StagedCrt $stage $lock
$standalone = Join-Path $root 'standalone'
$leanBin = [IO.Directory]::CreateDirectory((Join-Path $standalone 'bin')).FullName
foreach ($dll in 'msvcp140.dll','vcruntime140.dll','vcruntime140_1.dll') {
  Copy-PinnedFile (Join-Path $crt $dll) (Join-Path $leanBin $dll) $lock.dlls.$dll
}
Assert-StagedCrt $standalone $lock -Standalone
Write-Fixture (Join-Path $leanBin 'vcruntime140.dll') 'changed'
Assert-Refused { Assert-StagedCrt $standalone $lock -Standalone } '^Input mismatch'

Add-Type -AssemblyName System.IO.Compression
$nupkg = Join-Path $root 'fixture.zip'
$output = [IO.File]::Create($nupkg)
try {
  $zip = [IO.Compression.ZipArchive]::new($output, [IO.Compression.ZipArchiveMode]::Create, $true)
  try {
    foreach ($pin in $lock.sdk.PSObject.Properties) {
      $bytes = [Text.Encoding]::UTF8.GetBytes($pin.Name)
      $entry = $zip.CreateEntry($pin.Name).Open()
      try { $entry.Write($bytes, 0, $bytes.Length) } finally { $entry.Dispose() }
      $sha = [Security.Cryptography.SHA256]::Create()
      try { $pin.Value = [BitConverter]::ToString($sha.ComputeHash($bytes)).Replace('-', '').ToLowerInvariant() }
      finally { $sha.Dispose() }
    }
    $null = $zip.CreateEntry('ignored.txt')
  } finally { $zip.Dispose() }
} finally { $output.Dispose() }
$lock.nupkg_sha256 = (Get-FileHash -LiteralPath $nupkg).Hash.ToLowerInvariant()
$lock.approved = $true
Assert-ReleaseLock $lock
$lock.schema = 2
Assert-Refused { Assert-ReleaseLock $lock } '^Unapproved packaging lock'
$lock.schema = 1
$lock.redist = '..'
Assert-Refused { Assert-ReleaseLock $lock } '^Invalid packaging lock'
$lock.redist = $lock.msvc
function New-FixtureManifest([string]$Edition) {
  $manifest = [ordered]@{
    edition=$Edition; files=$files; toolchain=@{msvc=$lock.msvc}
    verified_inputs=(Get-VerifiedInputs $lock ($Edition -eq 'server'))
  }
  return ($manifest | ConvertTo-Json -Depth 6 | ConvertFrom-Json)
}
$server = New-FixtureManifest 'server'
Assert-ReleasePackageInputs $server 'server' $stage $lock
$server | Add-Member -NotePropertyName developer_inputs -NotePropertyValue $true
Assert-Refused { Assert-ReleasePackageInputs $server 'server' $stage $lock } '^Unpinned release package'
$server = New-FixtureManifest 'server'
$server.verified_inputs.dlls | Add-Member -NotePropertyName 'extra.dll' -NotePropertyValue ('a' * 64)
Assert-Refused { Assert-ReleasePackageInputs $server 'server' $stage $lock } '^Wrong dlls file set'
$server = New-FixtureManifest 'server'
Write-Fixture (Join-Path $bin 'msvcp140.dll') 'substitution'
Assert-Refused { Assert-ReleasePackageInputs $server 'server' $stage $lock } '^Input mismatch'
Write-Fixture (Join-Path $bin 'msvcp140.dll') 'msvcp140.dll'

$archive = Open-PinnedFile $nupkg $lock.nupkg_sha256
try {
  Assert-ReadHeld $nupkg
  $sdk = Expand-ReleaseSdk $archive $root $lock
  if (Test-Path -LiteralPath (Join-Path $sdk 'ignored.txt')) { throw 'Unselected member extracted' }
} finally { $archive.Dispose() }
$aliasPath = Join-Path $root 'redirected'
New-Item -ItemType Junction -Path $aliasPath -Target $sdk | Out-Null
try { Assert-Refused { Assert-ReleaseSdk $aliasPath $lock } '^Redirected packaging input' }
finally { [IO.Directory]::Delete($aliasPath) }
$handles = [Collections.Generic.List[IO.Stream]]::new()
try {
  Assert-ReleaseSdk $sdk $lock $handles
  foreach ($pin in $lock.sdk.PSObject.Properties) { Assert-ReadHeld (Join-Path $sdk $pin.Name) }
} finally { foreach ($stream in $handles) { $stream.Dispose() } }
foreach ($pin in $lock.sdk.PSObject.Properties) {
  $path = Join-Path $sdk $pin.Name
  Write-Fixture $path 'substituted'
  Assert-Refused { Assert-ReleaseSdk $sdk $lock } '^Input mismatch'
  Write-Fixture $path $pin.Name
}
Write-Fixture (Join-Path $sdk 'build/native/include/shadow.h') 'shadow'
Assert-Refused { Assert-ReleaseSdk $sdk $lock } '^Wrong WebView2 include file set'
foreach ($pin in (Get-StagedSdkPins $lock).GetEnumerator()) {
  $source = @($lock.sdk.PSObject.Properties | Where-Object Value -EQ $pin.Value)[0].Name
  $path = Join-Path $stage $pin.Key
  Write-Fixture $path $source
  $files[$pin.Key] = $pin.Value
}
$full = New-FixtureManifest 'full'
Assert-ReleasePackageInputs $full 'full' $stage $lock
$full.verified_inputs.webview_version = 'other'
Assert-Refused { Assert-ReleasePackageInputs $full 'full' $stage $lock } '^Invalid pin webview_version'
$full = New-FixtureManifest 'full'
$full.files.'bin/WebView2Loader.dll' = '0' * 64
Assert-Refused { Assert-ReleasePackageInputs $full 'full' $stage $lock } '^Invalid staged identity'
$full = New-FixtureManifest 'full'
Write-Fixture (Join-Path $bin 'WebView2Loader.dll') 'different'
Assert-Refused { Assert-ReleasePackageInputs $full 'full' $stage $lock } '^Input mismatch'
Write-Host 'RESULT package_inputs pass'
