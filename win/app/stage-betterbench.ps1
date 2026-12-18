#Requires -Version 5.1
param(
  [Parameter(Mandatory)][string]$Repo,
  [Parameter(Mandatory)][string]$BuildDir,
  [Parameter(Mandatory)][string]$PythonDir,
  [Parameter(Mandatory)][string]$Notices
)
$ErrorActionPreference = 'Stop'
$benchVersion = '26.12.2.2'
$benchCommit = 'a8269df081461ad1eb520660bbeaf259850614ca'
$numpyVersion = '2.5.5'
$numpyTag = 'cp313-cp313-win_amd64'
$distName = "numpy-$numpyVersion.dist-info"
$site = Join-Path $Repo '.venv\Lib\site-packages'
$dist = Join-Path $site $distName
$record = Join-Path $dist 'RECORD'
$out = Join-Path $PythonDir 'Lib\site-packages'
if (-not (Test-Path -LiteralPath $record -PathType Leaf)) {
  throw "Bundling BetterBench requires NumPy $numpyVersion ($numpyTag) in $site."
}
$metadata = [IO.File]::ReadAllText((Join-Path $dist 'METADATA'))
$wheel = [IO.File]::ReadAllText((Join-Path $dist 'WHEEL'))
if ($metadata -notmatch "(?m)^Version: $([regex]::Escape($numpyVersion))\s*$" -or
    $wheel -notmatch "(?m)^Tag: $numpyTag\s*$") { throw 'The NumPy metadata does not match the app runtime pin.' }

# Check the local installation against pip's wheel RECORD before using its binaries.
$sha = [Security.Cryptography.SHA256]::Create()
try {
  foreach ($entry in (Import-Csv -LiteralPath $record -Header Path,Hash,Size)) {
    if ($entry.Path -notmatch "^(numpy|numpy\.libs|$([regex]::Escape($distName)))/" -or -not $entry.Hash) { continue }
    if ($entry.Path -match '(^|/)\.\.?(/|$)|\\|:' -or $entry.Hash -notmatch '^sha256=') {
      throw 'NumPy RECORD contains an invalid runtime file entry.'
    }
    $file = Join-Path $site $entry.Path
    $stream = [IO.File]::OpenRead($file)
    try {
      $digest = [Convert]::ToBase64String($sha.ComputeHash($stream)).TrimEnd('=').Replace('+','-').Replace('/','_')
      if ($entry.Hash -cne "sha256=$digest") { throw "NumPy RECORD disagrees with $($entry.Path)." }
    } finally { $stream.Dispose() }
  }
} finally { $sha.Dispose() }

# Extract tracked source from the exact pin. The checkout's editable installation is never copied.
$source = Join-Path $BuildDir "betterbench-$($benchCommit.Substring(0, 7))"
New-Item -ItemType Directory -Force -Path $source, $out | Out-Null
$archive = Join-Path $source 'source.tar'
& git -C $Repo archive --format=tar -o $archive $benchCommit -- betterbench corpus config LICENSE
if ($LASTEXITCODE -ne 0) { throw "BetterBench source commit $benchCommit is required in $Repo." }
& (Join-Path $env:SystemRoot 'System32\tar.exe') -xf $archive -C $source
if ($LASTEXITCODE -ne 0) { throw 'Could not extract the pinned BetterBench source.' }
$benchInit = [IO.File]::ReadAllText((Join-Path $source 'betterbench\__init__.py'))
if ($benchInit -notmatch "version__\s*=\s*`"$([regex]::Escape($benchVersion))`"") { throw 'The BetterBench source did not match its version pin.' }
Copy-Item -LiteralPath (Join-Path $source 'betterbench') -Destination $out -Recurse
Copy-Item -LiteralPath (Join-Path $source 'corpus'), (Join-Path $source 'config') -Destination (Join-Path $out 'betterbench') -Recurse
Copy-Item -LiteralPath (Join-Path $source 'LICENSE') -Destination (Join-Path $Notices 'betterbench.LICENSE')
Copy-Item -LiteralPath (Join-Path $dist 'licenses\LICENSE.txt') -Destination (Join-Path $Notices 'numpy.LICENSE.txt')

$copyOptions = @('/E', '/R:0', '/W:0', '/XJ', '/XD', '__pycache__', 'tests',
                 '/XF', '*.pyc', '*.pdb', '/NJH', '/NJS', '/NDL', '/NFL')
foreach ($name in 'numpy', 'numpy.libs', $distName) {
  & robocopy.exe (Join-Path $site $name) (Join-Path $out $name) @copyOptions | Out-Null
  if ($LASTEXITCODE -ge 8) { throw "Could not stage $name (robocopy exit $LASTEXITCODE)." }
}

[ordered]@{
  version = $benchVersion
  source_commit = $benchCommit
  numpy = [ordered]@{ version = $numpyVersion; wheel_tag = $numpyTag
                      record_sha256 = (Get-FileHash -LiteralPath $record -Algorithm SHA256).Hash.ToLowerInvariant() }
}
