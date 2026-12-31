# Exercise setup and build policy without installing anything or querying physical adapters.
$ErrorActionPreference = 'Stop'
$source = [IO.File]::ReadAllText((Join-Path $PSScriptRoot '..\setup.ps1'))
$errors = $null
$tree = [Management.Automation.Language.Parser]::ParseInput($source, [ref]$null, [ref]$errors)
if ($errors) { throw "$errors" }
$card = $tree.Find({param($node)
  $node -is [Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Get-BrillianceSetupChip'
}, $false)
. ([scriptblock]::Create($card.Extent.Text))
$buildSource = [IO.File]::ReadAllText((Join-Path $PSScriptRoot '..\build.ps1'))
$buildTree = [Management.Automation.Language.Parser]::ParseInput($buildSource, [ref]$null, [ref]$errors)
if ($errors) { throw "$errors" }
$guard = $buildTree.Find({param($node)
  $node -is [Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Assert-KernelFamily'
}, $false)
. ([scriptblock]::Create($guard.Extent.Text))
function Assert-Refused([scriptblock]$Action, [string]$Reason) {
  try { & $Action } catch {
    if ($_.Exception.Message -notlike "*$Reason*") { throw }
    return
  }
  throw "Expected refusal ($Reason) for $Action"
}
foreach ($row in @(
  @('AMD Radeon RX 7900 XTX', 'gfx1100'), @('Radeon RX 7900 XT', 'gfx1100'),
  @('RX7900GRE', 'gfx1100'), @('RX 9070 XT', 'gfx1201'), @('RX 9060 XT', 'gfx1200'),
  @('Radeon AI PRO R9700', 'gfx1201'), @('Radeon RX 7800 XT', 'gfx1101'),
  @('RX7700XT', 'gfx1101'), @('AMD Radeon RX 7600', 'gfx1102'),
  @('Radeon RX 7600 XT', 'gfx1102'), @('RX7600XT', 'gfx1102'),
  @('AMD Radeon RX 7650 GRE', 'gfx1102'), @('RX7650GRE', 'gfx1102'),
  @('RX 7650', ''), @('RX7650XT', ''), @('RX 7650M GRE', ''), @('RX 76500 GRE', ''),
  @('RX7650GREX', ''), @('RX 7650 GRE XT', ''),
  @('RX 7700S', ''), @('RX 7800 XTX', ''), @('RX 79000', ''),
  @('RX 7600S', ''), @('RX 7600M XT', ''), @('RX 7600 XTX', ''),
  @('RX 7600 GRE', ''), @('RX 76000', '')
)) {
  if ("$(Get-BrillianceSetupChip $row[0])" -cne $row[1]) { throw "wrong chip for $($row[0])" }
}
$start = $source.IndexOf('$DefaultTargets =')
$end = $source.IndexOf('$FfmpegInner ', $start)
$policy = [scriptblock]::Create($source.Substring($start, $end - $start))
$kernels = Join-Path $env:RAD_TEST_TMPDIR ("target-" + [guid]::NewGuid())
$Manifest = Join-Path $kernels 'toolchain.json'
$r3 = Join-Path $kernels 'libr3d.dll'
$r4 = Join-Path $kernels 'libr4d.dll'
[void][IO.Directory]::CreateDirectory($kernels)
try {
  $GpuTarget = @()
  . $policy
  if (($GpuTargets -join ';') -cne 'gfx1201;gfx1200') { throw 'default GPU package changed' }
  if ($DeviceSha.gfx1100 -notmatch '^[0-9a-f]{64}$') { throw 'missing device wheel pin' }
  foreach ($chip in 'gfx1100', 'gfx1101', 'gfx1102') {
    $GpuTarget = @("$($chip.ToUpperInvariant()),$chip")
    . $policy
    if (($GpuTargets -join ';') -cne $chip) { throw "explicit $chip selection failed" }
    [IO.File]::WriteAllText($Manifest, ('{"gpu_targets":["' + $chip + '"]}'))
    $GpuTarget = @()
    . $policy
    if (($GpuTargets -join ';') -cne $chip) { throw "setup lost $chip selection" }
    Assert-KernelFamily $GpuTargets $kernels
  }
  [IO.File]::WriteAllText($Manifest, '{"gpu_target":"gfx1101"}')
  . $policy
  $device = @($Pins | Where-Object { $_.key -like 'rocm-device-*' })
  if ($device.Count -ne 1 -or $device[0].key -ne 'rocm-device-gfx1101' -or
      $device[0].url -cne 'https://stable.repo.amd.com/rocm/core/whl-next/rocm-sdk-device-gfx1101/rocm_sdk_device_gfx1101-10.2.0-py3-none-win_amd64.whl' -or
      $device[0].sha -cne '4f6d0be252216e5788625591289f2219637a803665e0c15df457ec3a88bd4a85') {
    throw 'wrong gfx1101 wheel or SHA-256'
  }
  [IO.File]::WriteAllText($Manifest, '{"gpu_target":"gfx1102"}')
  . $policy
  $device = @($Pins | Where-Object { $_.key -like 'rocm-device-*' })
  if ($device.Count -ne 1 -or $device[0].key -ne 'rocm-device-gfx1102' -or
      $device[0].url -cne 'https://stable.repo.amd.com/rocm/core/whl-next/rocm-sdk-device-gfx1102/rocm_sdk_device_gfx1102-10.2.0-py3-none-win_amd64.whl' -or
      $device[0].sha -cne 'a48583e408ca559c4c95e4f371a618e8a8a6c62c6750a793072ed175775e2f08') {
    throw 'wrong gfx1102 wheel or SHA-256'
  }
  $GpuTarget = @('gfx1102;gfx1101;gfx1100')
  . $policy
  if (($GpuTargets -join ';') -cne 'gfx1100;gfx1101;gfx1102') { throw 'wrong RDNA3 target order' }
  foreach ($chip in 'gfx1100', 'gfx1101', 'gfx1102') {
    foreach ($other in 'gfx1200', 'gfx1201') {
      Assert-Refused { ConvertTo-TargetList "$other,$chip" } 'RDNA3 and RDNA4'
      Assert-Refused { Assert-KernelFamily @($chip, $other) $kernels } 'RDNA3 and RDNA4'
    }
  }
  # gfx11-generic is a build-only compiler target; setup stays on concrete device wheels.
  Assert-Refused { ConvertTo-TargetList 'gfx11-generic' } 'not one of'
  $GpuTarget = @()
  foreach ($manifestTargets in '["gfx1102","gfx1201"]', '["gfx1101","gfx1200"]') {
    [IO.File]::WriteAllText($Manifest, ('{"gpu_targets":' + $manifestTargets + '}'))
    Assert-Refused $policy 'RDNA3 and RDNA4'
  }

  [IO.File]::WriteAllText($r3, '')
  foreach ($chip in 'gfx1100', 'gfx1101', 'gfx1102', 'gfx11-generic') {
    Assert-KernelFamily $chip $kernels
  }
  Assert-KernelFamily @('gfx1100', 'gfx1101', 'gfx1102') $kernels
  Assert-KernelFamily @('gfx11-generic', 'gfx1102') $kernels
  Assert-Refused { Assert-KernelFamily $DefaultTargets $kernels } 'Incompatible kernels'
  foreach ($other in 'gfx1200', 'gfx1201') {
    Assert-Refused { Assert-KernelFamily @('gfx11-generic', $other) $kernels } 'RDNA3 and RDNA4'
  }
  [IO.File]::Delete($r3)
  [IO.File]::WriteAllText($r4, '')
  Assert-KernelFamily $DefaultTargets $kernels
  Assert-Refused { Assert-KernelFamily 'gfx1101' $kernels } 'Incompatible kernels'
} finally {
  foreach ($path in $Manifest, $r3, $r4) { [IO.File]::Delete($path) }
  [IO.Directory]::Delete($kernels)
}
'Windows GPU setup checks passed'
