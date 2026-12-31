# Shared by host tests that exercise the real CLI in a checkout or a temporary package.
function Get-ServePython {
  $python = Join-Path $PSScriptRoot '..\..\.toolchain\python\python.exe'
  if (Test-Path -LiteralPath $python -PathType Leaf) { return (Resolve-Path -LiteralPath $python).Path }
  return (Get-Command python.exe -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
}

function Install-ServeFixture([Parameter(Mandatory)][string]$Root) {
  & (Get-ServePython) -I -B (Join-Path $PSScriptRoot 'dashboard_fixture.py') $Root
  if ($LASTEXITCODE -ne 0) { throw "Cannot install the manager fixture in $Root (exit $LASTEXITCODE)" }
}

function Install-RuntimeFixtures([Parameter(Mandatory)][string]$Root) {
  & (Get-ServePython) -I -B (Join-Path $PSScriptRoot 'runtime_fixtures.py') $Root
  if ($LASTEXITCODE -ne 0) { throw "Cannot install the runtime validator fixtures in $Root (exit $LASTEXITCODE)" }
}
