#Requires -Version 5.1
<#
.SYNOPSIS
  Exercise the packaged and checkout rad-export.cmd with isolated Python fixtures.
  No real converter, tensor library, model, network or GPU. Exit 77 without fixture Python.
#>
param()
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$script:failed = 0
$script:checks = 0
function Check([bool]$ok, [string]$what) {
  $script:checks++
  if (-not $ok) { $script:failed++; Write-Host "  FAIL $what" }
}
function Invoke-Export([string]$wrapper) {
  $ErrorActionPreference = 'Continue'  # PowerShell 5.1 wraps native stderr as error records
  $lines = & $wrapper --config $noConfig @args 2>&1 | ForEach-Object { "$_" }
  $script:rc = $LASTEXITCODE
  $lines -join [Environment]::NewLine
}

. (Join-Path $PSScriptRoot 'serve_fixture.ps1')
$base = $env:RAD_TEST_TMPDIR
if (-not $base) { $base = Join-Path $repo 'artifacts' }
$tmp = Join-Path $base ("brl-rad-export-test-" + [Guid]::NewGuid().ToString('N'))
$pkg = Join-Path $tmp 'Brilliance pkg'
$bin = Join-Path $pkg 'bin'
$cmd = Join-Path $bin 'rad-export.cmd'
$recipes = Join-Path $pkg 'share\radiance\recipes'
$runtime = Join-Path $pkg 'runtime\python'
$noConfig = Join-Path $tmp 'no-config.json'
$merged = Join-Path $tmp 'merged checkpoint'
$adapter = Join-Path $tmp 'my adapter'
$out = Join-Path $tmp 'my output.rad'
$savedPath = $env:PATH
$savedVenv = $env:VIRTUAL_ENV
$savedPython = $env:BRILLIANCE_EXPORT_PYTHON
New-Item -ItemType Directory $bin, $recipes, $merged, $adapter | Out-Null
try {
  if ((Test-Path (Join-Path $repo '.toolchain\python\python.exe')) -or (Get-Command python.exe -ErrorAction SilentlyContinue)) {
    Install-ServeFixture $pkg
  } elseif (Get-Command py.exe -ErrorAction SilentlyContinue) {
    & py.exe -3 -I -B (Join-Path $PSScriptRoot 'dashboard_fixture.py') $pkg
    if ($LASTEXITCODE -ne 0) { throw 'Cannot stage the test runtime' }
  } else {
    Write-Host 'rad_export_cmd_test: no Python 3 to stage the fixture, skipped'
    exit 77
  }
  Copy-Item (Join-Path $repo 'win\libexec\rad-export.cmd') $bin
  Copy-Item (Join-Path $repo 'tools\rad-export') $bin
  $src = @(Get-ChildItem (Join-Path $repo 'data\recipes') -Filter '*.recipe' | Select-Object -First 3)
  $src | Copy-Item -Destination $recipes
  [IO.File]::WriteAllText((Join-Path $recipes 'local.recipe'), '# local fixture')
  [IO.File]::WriteAllText((Join-Path $merged 'config.json'), '{}')

  # As the converter, an isolated python.exe runs the checkpoint directory's __main__.py.
  # This exercises the actual subprocess and output checks, including paths with spaces.
  Copy-Item (Join-Path $runtime 'python.exe') (Join-Path $bin 'rad-convert.exe')
  Copy-Item (Join-Path $runtime '*.dll') $bin
  Copy-Item (Join-Path $runtime 'python._pth') (Join-Path $bin 'rad-convert._pth')
  [IO.File]::WriteAllText((Join-Path $merged '__main__.py'), @'
from pathlib import Path
import sys
assert sys.argv[1] == "-o" and sys.argv[3] == "--recipe"
assert Path(sys.argv[4]).read_text() == "# local fixture"
Path(sys.argv[2]).write_text("fixture output")
'@)

  $env:PATH = Join-Path $env:SystemRoot 'System32'
  $env:VIRTUAL_ENV = $null
  $env:BRILLIANCE_EXPORT_PYTHON = Join-Path $tmp 'absent python.exe'
  $text = Invoke-Export $cmd --list-recipes --json
  Check ($rc -eq 0) "list recipes with no system Python ($rc) $text"
  foreach ($r in $src) { Check ($text.Contains($r.BaseName)) "lists $($r.BaseName) beside the converter $text" }
  $text = Invoke-Export $cmd --recipe local $merged -o $out
  Check ($rc -eq 0 -and (Test-Path $out) -and [IO.File]::ReadAllText($out) -eq 'fixture output') "merged export ($rc) $text"

  $text = Invoke-Export $cmd --list-recipes --rad-convert (Join-Path $tmp 'other\rad-convert.exe')
  Check ($rc -eq 1 -and $text -match 'no recipes next to') "honours --rad-convert and returns failure ($rc) $text"
  $text = Invoke-Export $cmd --no-such-option
  Check ($rc -eq 2) "returns argparse status ($rc) $text"

  # Empty safetensors headers suffice to reach the optional import without loading any tensors.
  [IO.File]::WriteAllText((Join-Path $adapter 'adapter_config.json'), '{"r":1,"lora_alpha":1}')
  $empty = [byte[]](2,0,0,0,0,0,0,0,123,125)
  [IO.File]::WriteAllBytes((Join-Path $adapter 'adapter_model.safetensors'), $empty)
  [IO.File]::WriteAllBytes((Join-Path $merged 'model.safetensors'), $empty)
  $fold = @('--recipe', 'local', $adapter, '--base', $merged, '-o', (Join-Path $tmp 'fold output.rad'))
  $text = Invoke-Export $cmd @fold --dry-run
  Check ($rc -eq 0 -and $text -match 'rad-convert ') "adapter preview stays bundled ($rc) $text"
  $env:BRILLIANCE_EXPORT_PYTHON = $null
  $text = Invoke-Export $cmd @fold
  Check ($rc -eq 1 -and $text -match 'torch and safetensors' -and $text -match 'BRILLIANCE_EXPORT_PYTHON') "no external Python ($rc) $text"

  $env:VIRTUAL_ENV = Join-Path $tmp 'training env'
  $scripts = Join-Path $env:VIRTUAL_ENV 'Scripts'
  New-Item -ItemType Directory $env:VIRTUAL_ENV | Out-Null
  Copy-Item -LiteralPath $runtime -Destination $scripts -Recurse
  $text = Invoke-Export $cmd @fold
  Check ($rc -eq 1 -and $text -match 'training env' -and $text -match 'torch and safetensors' -and $text -notmatch 'Traceback') "missing imports ($rc) $text"
  $env:BRILLIANCE_EXPORT_PYTHON = Join-Path $scripts 'python.exe'
  $env:VIRTUAL_ENV = Join-Path $tmp 'other env'
  $text = Invoke-Export $cmd @fold
  Check ($rc -eq 1 -and $text -match 'training env' -and $text -match 'torch and safetensors') "explicit Python wins ($rc) $text"

  $env:VIRTUAL_ENV = $null
  $env:BRILLIANCE_EXPORT_PYTHON = $null
  $env:PATH = "$scripts;$env:PATH"
  Rename-Item -LiteralPath (Join-Path $runtime 'python.exe') -NewName 'missing.exe'
  $text = Invoke-Export $cmd --list-recipes
  Check ($rc -eq 1 -and $text -match 'Full ZIP') "missing package runtime asks for repair despite PATH Python ($rc) $text"

  $libexec = Join-Path $tmp 'win\libexec'
  $tools = Join-Path $tmp 'tools'
  New-Item -ItemType Directory $libexec, $tools | Out-Null
  New-Item -ItemType File (Join-Path $tmp 'CMakeLists.txt') | Out-Null
  Copy-Item $cmd $libexec
  Copy-Item (Join-Path $bin 'rad-export') $tools
  $text = Invoke-Export (Join-Path $libexec 'rad-export.cmd') --list-recipes --json --recipes-dir $recipes
  Check ($rc -eq 0 -and $text -match '"local"') "checkout uses tools\rad-export and PATH Python ($rc) $text"
} finally {
  $env:PATH = $savedPath
  $env:VIRTUAL_ENV = $savedVenv
  $env:BRILLIANCE_EXPORT_PYTHON = $savedPython
  Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
}
Write-Host "rad_export_cmd_test: $($script:checks - $script:failed) of $($script:checks) checks hold"
if ($script:failed) { exit 1 }
exit 0
