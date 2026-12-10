param(
  [Parameter(Mandatory)][string]$Goose,
  [Parameter(Mandatory)][string]$Lean,
  [Parameter(Mandatory)][string]$Engine,
  [Parameter(Mandatory)][string]$Stopper,
  [Parameter(Mandatory)][string]$Scratch
)
$ErrorActionPreference = 'Stop'
$env:TEMP = $env:TMP = $env:LOCALAPPDATA = $Scratch
$port = [int]$env:RED_SCHED_PORT
$shell = Join-Path $env:SystemRoot 'System32/WindowsPowerShell/v1.0/powershell.exe'
$tree = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$live = Join-Path $PSScriptRoot 'goose_schedules_live.py'
$fixture = Join-Path $Scratch ('cpu-' + [Guid]::NewGuid().ToString('N'))
New-Item -Path $fixture -ItemType Directory | Out-Null
$enginePid = $null
try {
  $lines = & $shell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File (Join-Path $tree 'win/serve.ps1') `
    minicpm5-2b-1card -Cpu -Exe $Engine -Background -NoPrompt -Listen 127.0.0.1 -Port $port -ApiKey off `
    -Log (Join-Path $fixture 'minicpm-cpu.log')
  $enginePid = $lines | Where-Object { "$_" -match '^\d+$' } | Select-Object -Last 1
  if ($LASTEXITCODE -or -not $enginePid) { throw 'CPU launch failed' }
  $ready = $false
  for ($i = 0; $i -lt 90; $i++) {
    try {
      $models = Invoke-RestMethod -Uri "http://127.0.0.1:$port/v1/models" -TimeoutSec 2
      if ($models.data | Where-Object { $_.id -eq 'minicpm5-2b' -and $_.state -in 'ready','resident' }) {
        $ready = $true
        break
      }
    } catch {
      if (-not (Get-Process -Id $enginePid -ErrorAction SilentlyContinue)) { throw 'CPU server exited before readiness' }
    }
    Start-Sleep -Seconds 1
  }
  if (-not $ready) { throw 'CPU server did not expose a resident MiniCPM5-2B' }
  & python -B $live $Goose $Lean $fixture local-loaded
  if ($LASTEXITCODE) { throw 'The resident CPU schedule check failed' }
} finally {
  if ($enginePid) {
    & $shell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File (Join-Path $tree 'win/tools/stop-server.ps1') `
      -ProcessId $enginePid -Exe $Stopper
    if ($LASTEXITCODE) { throw 'CPU server did not stop cooperatively' }
    Write-Output 'RESULT schedules-cpu-stop pass'
  }
}
& python -B $live $Goose $Lean $fixture local-unloaded
if ($LASTEXITCODE) { throw 'The unloaded CPU schedule check failed' }
