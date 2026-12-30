# Compatibility only. All policy and process control live in Python.
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root 'runtime\python\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    if ((Test-Path -LiteralPath "$root\cmake\RadWindows.cmake") -and
        -not (Test-Path -LiteralPath "$root\MANIFEST.json")) {
        $python = Join-Path $root '..\.toolchain\python\python.exe'
        if (-not (Test-Path -LiteralPath $python)) { $python = (Get-Command python.exe -CommandType Application -ErrorAction Stop).Source }
    } else {
        Write-Output 'Brilliance needs its bundled Python. Run Updater.exe -Recovery -Repair.'
        exit 1
    }
}
$old = [Console]::OutputEncoding
try {
    [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
    $ErrorActionPreference = 'Continue'
    & $python -I -B "$PSScriptRoot\manage.py" @args 2>&1 | ForEach-Object { "$_" }
    $status = $LASTEXITCODE
} finally {
    [Console]::OutputEncoding = $old
}
exit $status
