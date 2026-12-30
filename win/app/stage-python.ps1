#Requires -Version 5.1
<#
.SYNOPSIS
  Stage the shared private Python runtime and the canonical engine-side Python modules.

.DESCRIPTION
  Independently callable staging step shared by win/app/stage-desktop.ps1 and other packaging
  entrypoints. Reads only -Toolchain and the checkout's win/engine modules: it needs no Desktop
  host, microPi or BetterBench input.

  Stages runtime\python (private CPython 3.13 without site-packages, caches or extension test
  modules) and engine\ (the modules serve.ps1 and Desktop use directly) under -StageDir.
  -Standalone stages only the helpers imported by Desktop.
  -Server also omits the GUI stack, Python development tools and the ctypes test module.
#>
[CmdletBinding()]
param(
  [Parameter(Mandatory)][string]$StageDir,
  [Parameter(Mandatory)][string]$Toolchain,
  [switch]$Server,
  [switch]$Standalone
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$win = Split-Path -Parent $PSScriptRoot

function Resolve-LocalInput([string]$path, [string]$label) {
  if (-not $path) { throw "$label is required" }
  if (-not (Test-Path -LiteralPath $path)) { throw "$label not found: $path" }
  return (Resolve-Path -LiteralPath $path).Path
}
function Assert-LocalFile([string]$path, [string]$label) {
  if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "$label not found: $path" }
}

$Toolchain = Resolve-LocalInput $Toolchain 'toolchain.json'
$StageDir = [IO.Path]::GetFullPath($StageDir)
$tool = Get-Content -LiteralPath $Toolchain -Raw | ConvertFrom-Json
Assert-LocalFile $tool.python 'toolchain.python'
$pythonSource = Split-Path -Parent $tool.python
Assert-LocalFile (Join-Path $pythonSource 'python313.dll') 'private CPython 3.13'

$privatePython = Join-Path $StageDir 'runtime\python'
New-Item -ItemType Directory -Force -Path $privatePython | Out-Null
foreach ($runtimeFile in 'python.exe', 'python313.dll', 'python3.dll', 'vcruntime140.dll', 'vcruntime140_1.dll', 'LICENSE.txt') {
  Copy-Item -LiteralPath (Join-Path $pythonSource $runtimeFile) -Destination $privatePython
}
# Omit installed packages, caches, development artefacts and CPython's extension test modules.
$copyRuntime = '/E', '/R:0', '/W:0', '/XJ', '/XD', 'site-packages', '__pycache__', 'nmake',
               '/XF', '*.pdb', '*.pyc', '*.lib', '*Config.sh', '_test*.pyd', '/NJH', '/NJS', '/NDL', '/NFL'
$dirs = 'DLLs', 'Lib'
if ($Server) {
  # No interactive Python tools or GUI dependencies in the headless runtime.
  $copyRuntime += '/XD', 'tkinter', 'idlelib', 'turtledemo', 'ensurepip', 'venv', '/XF', 'turtle.py', '_tkinter.pyd', 'tcl86t.dll', 'tk86t.dll', '_ctypes_test.pyd'
} else {
  $dirs += 'tcl'
}
foreach ($dir in $dirs) {
  & robocopy.exe (Join-Path $pythonSource $dir) (Join-Path $privatePython $dir) @copyRuntime | Out-Null
  if ($LASTEXITCODE -ge 8) { throw "robocopy failed copying private Python's $dir ($LASTEXITCODE)" }
}

# Keep the module list in the same trusted contract that audits the fresh stage.
$engineDir = Join-Path $StageDir 'engine'
New-Item -ItemType Directory -Force -Path $engineDir | Out-Null
$mode = if ($Standalone) { 'desktop' } else { 'server' }
$management = & $tool.python -I -B (Join-Path $win 'engine\components.py') --modules $mode
if ($LASTEXITCODE -or -not $management) { throw 'Could not read the management module inventory.' }
foreach ($file in $management) {
  Assert-LocalFile (Join-Path $win "engine\$file") "engine\$file"
  Copy-Item -LiteralPath (Join-Path $win "engine\$file") -Destination $engineDir
}

[ordered]@{
  pythonDir = $privatePython
  engineDir = $engineDir
}
