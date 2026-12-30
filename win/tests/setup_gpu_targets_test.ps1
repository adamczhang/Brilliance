# Exercise setup policy without installing anything or querying the physical adapters.
$ErrorActionPreference = 'Stop'
$source = [IO.File]::ReadAllText((Join-Path $PSScriptRoot '..\setup.ps1'))
$errors = $null
$tree = [Management.Automation.Language.Parser]::ParseInput($source, [ref]$null, [ref]$errors)
if ($errors) { throw "$errors" }
$card = $tree.Find({param($node)
  $node -is [Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Get-BrillianceSetupChip'
}, $false)
. ([scriptblock]::Create($card.Extent.Text))
foreach ($row in @(
  @('AMD Radeon RX 7900 XTX', 'gfx1100'), @('Radeon RX 7900 XT', 'gfx1100'),
  @('RX7900GRE', 'gfx1100'), @('RX 9070 XT', 'gfx1201'), @('RX 9060 XT', 'gfx1200'),
  @('Radeon AI PRO R9700', 'gfx1201'), @('AMD Radeon RX 7650 GRE', 'gfx1102'),
  @('RX7650GRE', 'gfx1102'), @('Radeon RX 7800 XT', ''), @('RX 79000', '')
)) {
  if ("$(Get-BrillianceSetupChip $row[0])" -cne $row[1]) { throw "wrong chip for $($row[0])" }
}
$start = $source.IndexOf('$DefaultTargets =')
$end = $source.IndexOf('$AmdIndex ', $start)
$policy = [scriptblock]::Create($source.Substring($start, $end - $start))
$Manifest = Join-Path $env:RAD_TEST_TMPDIR ("target-" + [guid]::NewGuid() + ".json")
try {
  $GpuTarget = @()
  . $policy
  if (($GpuTargets -join ';') -cne 'gfx1201;gfx1200') { throw 'default GPU package changed' }
  if ($DeviceSha.gfx1100 -notmatch '^[0-9a-f]{64}$') { throw 'missing device wheel pin' }
  if ($DeviceSha.gfx1102 -notmatch '^[0-9a-f]{64}$') { throw 'missing gfx1102 device wheel pin' }
  $GpuTarget = @('GFX1100,gfx1100')
  . $policy
  if (($GpuTargets -join ';') -cne 'gfx1100') { throw 'explicit gfx1100 selection failed' }
  $GpuTarget = @('gfx1102')
  . $policy
  if (($GpuTargets -join ';') -cne 'gfx1102') { throw 'explicit gfx1102 selection failed' }
  $GpuTarget = @('GFX1100,gfx1100')
  . $policy
  [IO.File]::WriteAllText($Manifest, '{"gpu_targets":["gfx1100"]}')
  $GpuTarget = @()
  . $policy
  if (($GpuTargets -join ';') -cne 'gfx1100') { throw 'setup lost previous selection' }
  $refused = $false
  try { ConvertTo-TargetList 'gfx1201,gfx1100' } catch { $refused = $true }
  if (!$refused) { throw 'mixed RDNA3 and RDNA4 selection was accepted' }
  $refused = $false
  try { ConvertTo-TargetList 'gfx1201,gfx1102' } catch { $refused = $true }
  if (!$refused) { throw 'mixed gfx1102 and RDNA4 selection was accepted' }
  $refused = $false
  try { ConvertTo-TargetList 'gfx1101' } catch { $refused = $true }
  if (!$refused) { throw 'an unpinned architecture was accepted' }
} finally {
  if (Test-Path -LiteralPath $Manifest) { Remove-Item -LiteralPath $Manifest }
}
'Windows GPU setup checks passed'
