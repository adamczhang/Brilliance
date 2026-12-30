#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: the manager's answers for models this release does not serve -- a removed profile
  name, a deprecated container by file name, repository or .rad header, a block-FP8 checkpoint
  folder, a -Fetch line naming one -- and that the shipped profiles and a supported container are
  not touched. No card is used, and no real model file is needed.
.DESCRIPTION
  ctest runs it (win\tests\CMakeLists.txt) with the radiance.exe of the build tree:
    powershell -File win\tests\deprecated_models_test.ps1 -Exe build-win\hip\bin\radiance.exe
  The containers are synthetic: a RAD2 header (abi\rad_format.h), its string blob and metadata,
  and nothing else. Every start is -WhatIf -Cpu, so radiance runs only as --check and the HIP
  runtime is never asked. Scratch goes under RAD_TEST_TMPDIR when it is set. Exit 0 when every
  check holds, 1 otherwise (each failure printed).
#>
param([Parameter(Mandatory)][string]$Exe)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'serve_fixture.ps1')
$python = Get-ServePython
$manager = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\engine\manage.py')).Path
$profiles = (Resolve-Path (Join-Path $PSScriptRoot '..\profiles')).Path
$Exe = (Resolve-Path -LiteralPath $Exe).Path
$script:failed = 0
$script:checks = 0
function Check([bool]$ok, [string]$what) {
  $script:checks++
  if (-not $ok) { $script:failed++; Write-Host "  FAIL $what" }
}
# Whitespace is ignored: PowerShell wraps a thrown message at the host's width.
function Has([string]$text, [string]$part) { return ($text -replace '\s', '').Contains(($part -replace '\s', '')) }
$see = 'Deprecated and unsupported models'

# Capture the isolated manager output and exit code. No card: -Cpu, HIP hidden.
function Serve([string[]]$a) {
  $names = 'HIP_VISIBLE_DEVICES', 'BRILLIANCE_SERVE_TEST_DEVICES', 'BRILLIANCE_MODEL_PATH', 'BRILLIANCE_MODEL_NAME', 'TEMP', 'TMP'
  $saved = @{}
  foreach ($k in $names) { $saved[$k] = [Environment]::GetEnvironmentVariable($k) }
  try {
    [Environment]::SetEnvironmentVariable('HIP_VISIBLE_DEVICES', '-1')
    [Environment]::SetEnvironmentVariable('BRILLIANCE_SERVE_TEST_DEVICES', 'none')
    [Environment]::SetEnvironmentVariable('BRILLIANCE_MODEL_PATH', $null)
    [Environment]::SetEnvironmentVariable('BRILLIANCE_MODEL_NAME', $null)
    # The manager's copy of a fleet less its dropped models goes to %TEMP%: keep it in the test's folder
    [Environment]::SetEnvironmentVariable('TEMP', $tmp); [Environment]::SetEnvironmentVariable('TMP', $tmp)
    $ErrorActionPreference = 'Continue'
    $o = & $python -I -B $manager serve @a 2>&1 | ForEach-Object { "$_" }
    return [pscustomobject]@{ Out = ($o -join "`n"); Rc = $LASTEXITCODE }
  } finally {
    $ErrorActionPreference = 'Stop'
    foreach ($k in $names) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
  }
}

# A synthetic .rad: the 232-byte header (magic, version, file_bytes, five string offsets, the
# section offsets and counts, reserved), then the string blob, then the metadata (RadFileKV: key,
# type 2 = string, pad, value; 24 bytes each). Only what the manager reads is filled in.
function New-Rad([string]$path, [string]$arch, [hashtable]$meta, [uint32]$version = 2, [uint32]$magic = 0x31444152) {
  $strings = New-Object IO.MemoryStream
  $strings.WriteByte(0)                       # offset 0: the empty string
  $off = @{}
  $put = {
    param([string]$s)
    if ($off.ContainsKey($s)) { return $off[$s] }
    $at = [uint64]$strings.Length
    $b = [Text.Encoding]::UTF8.GetBytes($s)
    $strings.Write($b, 0, $b.Length); $strings.WriteByte(0)
    $off[$s] = $at
    return $at
  }
  $archOff = & $put $arch
  $kv = @()
  foreach ($k in $meta.Keys) { $kv += , @((& $put $k), (& $put ([string]$meta[$k]))) }
  while ($strings.Length % 8) { $strings.WriteByte(0) }
  $strOff = [uint64]232; $strBytes = [uint64]$strings.Length
  $metaOff = $strOff + $strBytes
  $total = $metaOff + [uint64](24 * $kv.Count)
  $ms = New-Object IO.MemoryStream
  $w = New-Object IO.BinaryWriter($ms)
  $w.Write([uint32]$magic); $w.Write([uint32]$version); $w.Write([uint64]$total)
  $w.Write([uint64]$archOff); $w.Write([uint64]$archOff); $w.Write([uint64]0); $w.Write([uint64]0); $w.Write([uint64]0)
  $w.Write([uint64]$strOff); $w.Write([uint64]$strBytes); $w.Write([uint64]$metaOff); $w.Write([uint64]$kv.Count)
  while ($ms.Length -lt 232) { $w.Write([byte]0) }
  $w.Write($strings.ToArray())
  foreach ($p in $kv) { $w.Write([uint64]$p[0]); $w.Write([uint32]2); $w.Write([uint32]0); $w.Write([uint64]$p[1]) }
  $w.Flush()
  [IO.File]::WriteAllBytes($path, $ms.ToArray())
}
function New-Profile([string]$path, [string[]]$entries, [string]$head = '') {
  $t = $head + "server:`n  host: 127.0.0.1`n  port: 18395`nmodels:`n"
  $i = 0
  foreach ($m in $entries) { $i++; $t += "  m${i}:`n    model: $m`n    tp: 1`n" }
  [IO.File]::WriteAllText($path, $t, (New-Object Text.UTF8Encoding($false)))
}

$root = $env:RAD_TEST_TMPDIR
if (-not $root) { $root = [IO.Path]::GetTempPath() }
$tmp = Join-Path $root ("brl-deprecated-test-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory $tmp | Out-Null
try {
  # ================================================================== removed profile names
  $r = Serve @('inkling2-mini-1card', '-WhatIf', '-Cpu', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out "no profile 'inkling2-mini-1card'") -and (Has $r.Out 'removed in Brilliance 0.3.2') -and
         (Has $r.Out 'StillDeadcode/inkling-2-mini-iq8r') -and (Has $r.Out 'StillDeadcode/inkling-2-mini-iq4r-v4') -and
         (Has $r.Out '& ".\Brilliance Server.cmd" inkling2-mini-iqr-v4-1card -Fetch') -and (Has $r.Out $see)) "0.3.1's inkling2-mini-1card:`n$($r.Out)"
  $r = Serve @('inkling2-mini-dspark-1card', '-WhatIf', '-Cpu', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out 'gostar77/inkling2-mini-i8-dspark-radiance') -and (Has $r.Out 'inkling2-mini-iqr-v4-1card')) "0.3.1's inkling2-mini-dspark-1card:`n$($r.Out)"
  $r = Serve @('flashnext-tp4', '-WhatIf', '-Cpu', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out 'Brilliance 0.2.2 profile') -and (Has $r.Out 'flashnext-4card')) "0.2.2's flashnext-tp4:`n$($r.Out)"
  $r = Serve @('deepseek41-tp2x2.psd1', '-WhatIf', '-Cpu', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out 'deepseek41-4card')) "0.2.2's deepseek41-tp2x2.psd1, named with its extension:`n$($r.Out)"
  $r = Serve @('no-such-profile-x', '-WhatIf', '-Cpu', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out "no profile 'no-such-profile-x' (looked for a file") -and -not (Has $r.Out $see)) "an unknown name keeps the plain message:`n$($r.Out)"

  # ================================================================== the profiles removed in 0.4.1
  # Old commands still name a replacement. Only public profiles belong in SUPPORT.md.
  $support = [IO.File]::ReadAllText((Join-Path $PSScriptRoot '..\SUPPORT.md'), [Text.Encoding]::UTF8)
  $removedTable = ($support -split '(?m)^### Profiles removed in 0\.4\.1')[1]
  $removedTable = if ($removedTable) { ($removedTable -split '(?m)^##')[0] } else { '' }
  $see041 = 'Profiles removed in 0.4.1'
  $removed041 = [ordered]@{
    'qwen27-8k-plain' = 'qwen27-preview'; 'qwen4-35b-1card-df2-nodraft' = 'qwen4-35b-1card-df2'
    'qwen4-35b-1card-df2-ngram-ram' = 'qwen4-35b-1card-df2'; 'flashnext-2card-fast' = 'flashnext-2card'
    'hy4-4card-dfly' = 'hy4-4card-m410'; 'hy4-2card-u4' = 'hy4-2card-m300'; 'hy4-2card-dfly' = 'hy4-2card-m300'
    'ernie55-4card-iq3rs' = 'ernie55-4card-iq3rs-ppc-dspark'; 'ernie55-4card-iq3rs-b32' = 'ernie55-4card-iq3rs-ppc-dspark'
    'ernie55-4card-iq3rs-dspark-b32' = 'ernie55-4card-iq3rs-ppc-dspark'; 'ernie55-4card-b32-dspark' = 'ernie55-4card'
    'ministral3-3b-1card-vision' = 'ministral3-3b-1card'
  }
  foreach ($n in $removed041.Keys) {
    $use = $removed041[$n]
    Check (-not (Test-Path (Join-Path $profiles "$n.yaml"))) "0.4.1's removed $n is not shipped"
    Check (Test-Path (Join-Path $profiles "$use.yaml")) "$n's replacement $use ships"
    if ($n -match '-b32(-|$)') {
      Check (-not $support.Contains($n)) "SUPPORT.md excludes the private variant $n"
    } else {
      Check ($removedTable.Contains("``$n``")) "SUPPORT.md's 'Profiles removed in 0.4.1' table lists $n"
    }
    $r = Serve @($n, '-WhatIf', '-Cpu', '-Exe', $Exe)
    Check ($r.Rc -ne 0 -and (Has $r.Out "no profile '$n'") -and (Has $r.Out 'removed in Brilliance 0.4.1') -and
           (Has $r.Out "Use instead: $use") -and (Has $r.Out $see041) -and -not (Has $r.Out $see)) "0.4.1's removed ${n}:`n$($r.Out)"
  }
  $r = Serve @('flashnext-2card-fast.yaml', '-WhatIf', '-Cpu', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out 'Use instead: flashnext-2card')) "0.4.1's flashnext-2card-fast, named with its extension:`n$($r.Out)"

  # ================================================================== the profile's model:, by name and repository
  $p = Join-Path $tmp 'old inkling.yaml'
  New-Profile $p @('D:/models/hf/StillDeadcode/inkling-2-mini-iq8r/inkling-2-mini-iq8r.rad  # 0.3.1')
  $r = Serve @($p, '-WhatIf', '-Cpu', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out "the profile's model for 'm1'") -and (Has $r.Out 'Inkling 2 Mini IQ8R') -and
         (Has $r.Out 'not served since 0.3.2 (Radiance 2.3)') -and (Has $r.Out 'recognised by its name, inkling-2-mini-iq8r.rad') -and
         (Has $r.Out 'inkling2-mini-iqr-v4-1card') -and -not (Has $r.Out 'radiance reads the profile as')) "an old Inkling file named in model:, though not on disk:`n$($r.Out)"
  New-Profile $p @('"gostar77/inkling2-mini-i8-dspark-radiance"')
  $r = Serve @($p, '-WhatIf', '-Cpu', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out 'recognised by its Hugging Face repository, gostar77/inkling2-mini-i8-dspark-radiance')) "a repository id in model::`n$($r.Out)"
  foreach ($c in @(@('C:/m/qwen3.8-next-flash-fp8-iq4r-moe.rad', 'flashnext-2card'), @('C:/m/glm-5.3-flash-mxfp4.rad', 'GLM-5.3-Flash'),
                   @('C:/m/qwen3.8-27b-exl3-6.00bpw-plain.rad', 'qwen27-preview'), @('C:/hf/Qwen/Qwen3.8-27B-FP8', 'qwen27-iq8r-1card'))) {
    New-Profile $p @($c[0])
    $r = Serve @($p, '-WhatIf', '-Cpu', '-Exe', $Exe)
    Check ($r.Rc -ne 0 -and (Has $r.Out 'not served since 0.3.0') -and (Has $r.Out $c[1])) "$($c[0]) is refused and names $($c[1]):`n$($r.Out)"
  }

  # mikoskinen's EXL3 DeepSeek container: Radiance 2.4 removed its format-14 experts (0.3.3)
  New-Profile $p @('C:/nowhere/deepseek-v4.1-flash-1017-ud-iq1_s-dspark-q8_0.rad')
  $r = Serve @($p, '-WhatIf', '-Cpu', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out 'deprecated DeepSeek-V4.1-Flash-1017') -and
         (Has $r.Out 'deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad') -and (Has $r.Out 'deepseek41-1214-minja.jinja')) "1017 migration advice:`n$($r.Out)"
  New-Profile $p @('C:/nowhere/deepseek-v4.1-flash-1017-exl3-2.25bpw.rad')
  $r = Serve @($p, '-WhatIf', '-Cpu', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out "mikoskinen's EXL3 DeepSeek-V4.1-Flash-1017 container") -and
         (Has $r.Out 'not served since 0.3.3 (Radiance 2.4)') -and (Has $r.Out 'format-14') -and
         (Has $r.Out 'Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD') -and (Has $r.Out 'deepseek41-4card') -and
         -not (Has $r.Out 'radiance reads the profile as')) "the EXL3 DeepSeek file is refused:`n$($r.Out)"
  New-Profile $p @('"mikoskinen/DeepSeek-V4.1-Flash-1017-exl3-2.25bpw-rad"')
  $r = Serve @($p, '-WhatIf', '-Cpu', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out 'recognised by its Hugging Face repository, mikoskinen/DeepSeek-V4.1-Flash-1017-exl3-2.25bpw-rad')) "the EXL3 DeepSeek repository is refused:`n$($r.Out)"
  $fx = Join-Path $tmp 'fetch exl3.yaml'
  New-Profile $fx @('C:/nowhere/x.rad') "# brilliance-fetch: mikoskinen/DeepSeek-V4.1-Flash-1017-exl3-2.25bpw-rad main deepseek-v4.1-flash-1017-exl3-2.25bpw.rad`n"
  $r = Serve @($fx, '-Fetch', '-WhatIf', '-Cpu', '-Exe', $Exe, '-ModelDir', (Join-Path $tmp 'store-x'))
  Check ($r.Rc -ne 0 -and (Has $r.Out "mikoskinen's EXL3") -and -not (Test-Path (Join-Path $tmp 'store-x'))) "-Fetch of the EXL3 DeepSeek file, refused before the fetcher:`n$($r.Out)"

  # ================================================================== by the .rad header (a renamed file)
  $ds = Join-Path $tmp 'renamed inkling.rad'
  New-Rad $ds 'inkling2' @{ 'model_type' = 'inkling2_loop'; 'draft.model_type' = 'inkling2_dspark' }
  New-Profile $p @('C:/nowhere/x.rad')
  $r = Serve @($p, '-Model', $ds, '-WhatIf', '-Cpu', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out "-Model's model for 'm1'") -and (Has $r.Out "with the release's DSpark drafter") -and
         (Has $r.Out 'recognised by its header, architecture inkling2 with draft.model_type inkling2_dspark') -and
         (Has $r.Out 'StillDeadcode/inkling-2-mini-iq4r-v4')) "a renamed DSpark Inkling container under -Model:`n$($r.Out)"
  $v1 = Join-Path $tmp 'old.rad'
  New-Rad $v1 'llama' @{} 1
  $r = Serve @($p, '-Model', $v1, '-WhatIf', '-Cpu', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out 'recognised by its header, .rad format version 1')) "a format-version-1 container:`n$($r.Out)"

  # ================================================================== a block-FP8 checkpoint folder
  $fp8 = Join-Path $tmp 'some-model-fp8'
  New-Item -ItemType Directory $fp8 | Out-Null
  [IO.File]::WriteAllText((Join-Path $fp8 'config.json'), '{"architectures": ["X"], "quantization_config": {"activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8", "weight_block_size": [128, 128]}}')
  New-Profile $p @($fp8)
  $r = Serve @($p, '-WhatIf', '-Cpu', '-Exe', $Exe)
  Check ($r.Rc -ne 0 -and (Has $r.Out 'a block-FP8 checkpoint') -and (Has $r.Out 'quant_method fp8 with weight_block_size [128, 128]')) "a block-FP8 folder:`n$($r.Out)"

  # ================================================================== -Fetch: refused before any transfer
  $fp = Join-Path $tmp 'fetch old.yaml'
  New-Profile $fp @('C:/nowhere/x.rad') "# brilliance-fetch: StillDeadcode/inkling-2-mini-iq8r main inkling-2-mini-iq8r.rad`n"
  $r = Serve @($fp, '-Fetch', '-WhatIf', '-Cpu', '-Exe', $Exe, '-ModelDir', (Join-Path $tmp 'store'))
  Check ($r.Rc -ne 0 -and (Has $r.Out "brilliance-fetch line: StillDeadcode/inkling-2-mini-iq8r/inkling-2-mini-iq8r.rad is Inkling 2 Mini IQ8R") -and
         -not (Has $r.Out 'serve: -Fetch: StillDeadcode') -and -not (Test-Path (Join-Path $tmp 'store'))) "-Fetch of a deprecated file, refused before the fetcher:`n$($r.Out)"

  # ================================================================== reported, not refused
  # several models: the deprecated entry is reported and left to radiance
  New-Profile $p @('C:/nowhere/minicpm5-2b-iq8r.rad', 'C:/nowhere/inkling-2-mini-iq8r.rad')
  $r = Serve @($p, '-WhatIf', '-Cpu', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and (Has $r.Out "serve: note: the profile's model for 'm2'") -and -not (Has $r.Out "model for 'm1'")) "a fleet with one deprecated entry:`n$($r.Out)"

  # ================================================================== supported: untouched
  $ok = Join-Path $tmp 'inkling-2-mini-iq4r-v4.rad'
  New-Rad $ok 'inkling2' @{ 'model_type' = 'inkling2_loop'; 'draft.model_type' = 'dflash2' }
  New-Profile $p @($ok)
  $r = Serve @($p, '-WhatIf', '-Cpu', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and -not (Has $r.Out $see) -and (Has $r.Out 'radiance reads the profile as')) "the IQ4R-V4 Inkling container is served:`n$($r.Out)"
  $r = Serve @($p, '-Check', '-Cpu', '-Exe', $Exe)
  Check ($r.Rc -eq 0 -and -not (Has $r.Out $see)) "-Check of the IQ4R-V4 Inkling container:`n$($r.Out)"
  $fp8row = Join-Path $tmp 'some-model-fp8-rows'
  New-Item -ItemType Directory $fp8row | Out-Null
  [IO.File]::WriteAllText((Join-Path $fp8row 'config.json'), '{"quantization_config": {"quant_method": "compressed-tensors"}}')
  New-Profile $p @($fp8row)
  $r = Serve @($p, '-WhatIf', '-Cpu', '-Exe', $Exe)
  Check (-not (Has $r.Out $see)) "a checkpoint folder that is not block FP8 is left to radiance:`n$($r.Out)"
  # every shipped profile: no deprecated model, by its name or by the header of a file on this machine
  foreach ($f in Get-ChildItem -LiteralPath $profiles -Filter '*.yaml') {
    $r = Serve @($f.FullName, '-WhatIf', '-Cpu', '-Exe', $Exe)
    Check (-not (Has $r.Out $see)) "the shipped profile $($f.Name) names no deprecated model:`n$($r.Out)"
  }
} finally {
  Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
Write-Host "deprecated_models_test: $($script:checks - $script:failed) of $($script:checks) checks hold"
if ($script:failed) { exit 1 }
exit 0
