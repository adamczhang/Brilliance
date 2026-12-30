#Requires -Version 5.1
# Keep the existing host-test entry point while exercising the same implementation as Desktop and CLI.
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'serve_fixture.ps1')
& (Get-ServePython) -I -B (Join-Path $PSScriptRoot 'engine_settings_test.py')
exit $LASTEXITCODE
