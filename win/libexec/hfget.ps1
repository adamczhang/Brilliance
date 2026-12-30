#Requires -Version 5.1
# Compatibility entry point for existing scripts. The shared Python manager
# handles previews, authenticated requests, verified transfers and resuming.
param(
  [Parameter(Position = 0)][string]$Repo,
  [Parameter(Position = 1)][string]$Dest,
  [Parameter(Position = 2)][string]$Rev = 'main',
  [Parameter(Position = 3)][string]$Only = '',
  [switch]$Plan,
  [switch]$PlanJson,
  [switch]$KeepParts,
  [string]$ResolvedTo = ''
)

$root = Split-Path -Parent $PSScriptRoot
if ((Split-Path -Leaf $PSScriptRoot) -eq 'brilliance') { $root = Split-Path -Parent $root }
foreach ($version in 'current','current.old') {
  if (Test-Path -LiteralPath "$root\$version" -ErrorAction Stop) {
    $root = Join-Path $root $version
    break
  }
}
$forward = Join-Path $root 'engine\forward.ps1'
if (-not (Test-Path -LiteralPath $forward -PathType Leaf)) {
  [Console]::Error.WriteLine("hfget: missing $forward")
  exit 2
}
$list = @()
if ($Repo) { $list += @('-Repo', $Repo) }
if ($Dest) { $list += @('-Dest', $Dest) }
$list += @('-Rev', $Rev)
if ($Only) { $list += @('-Only', $Only) }
if ($Plan) { $list += '-Plan' }
if ($PlanJson) { $list += '-PlanJson' }
if ($KeepParts) { $list += '-KeepParts' }
if ($ResolvedTo) { $list += @('-ResolvedTo', $ResolvedTo) }
& $forward hfget @list
exit $LASTEXITCODE
