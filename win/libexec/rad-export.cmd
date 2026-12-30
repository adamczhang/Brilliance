@echo off
rem Brilliance: use the private runtime for the standard library. The script can tell a real
rem LoRA fold from a dry run or merged checkpoint after parsing all the arguments.
rem rad-export finds rad-convert on PATH. A package's bin\ (this folder) is not on PATH when the ZIP
rem is unpacked, so this folder goes first: the rad-convert beside this file is the one it runs, and
rem its recipes (..\share\radiance\recipes) are the ones it lists. --rad-convert PATH still chooses
rem another.
rem The exit status is rad-export's, so a failed export fails its caller. No parenthesised block
rem around the run: %errorlevel% inside one is read when the block is parsed, before Python runs,
rem and a bare `exit /b` there gave PowerShell 0 after a failure.
setlocal DisableDelayedExpansion
set "PATH=%~dp0;%PATH%"
set "NoDefaultCurrentDirectoryInExePath=1"
rem Only win\libexec in a checkout can fall back to a developer's Python. A damaged
rem package must never pick up another copy of the script or runtime above its root.
for %%I in ("%~dp0..\..\win\libexec\rad-export.cmd") do if /i not "%%~fI"=="%~f0" goto package
if not exist "%~dp0..\..\CMakeLists.txt" goto package
set "BRL_RAD_EXPORT_SCRIPT=%~dp0..\..\tools\rad-export"
if not exist "%BRL_RAD_EXPORT_SCRIPT%" goto repair
set "BRL_RAD_EXPORT_PY=%~dp0..\..\.toolchain\python\python.exe"
if exist "%BRL_RAD_EXPORT_PY%" goto bundled
set "BRL_RAD_EXPORT_BUNDLED="
set "BRL_RAD_EXPORT_PY=%BRILLIANCE_EXPORT_PYTHON%"
if not defined BRL_RAD_EXPORT_PY if defined VIRTUAL_ENV set "BRL_RAD_EXPORT_PY=%VIRTUAL_ENV%\Scripts\python.exe"
if defined BRL_RAD_EXPORT_PY goto external
where.exe /q $PATH:py.exe && goto launcher
where.exe /q $PATH:python.exe && set "BRL_RAD_EXPORT_PY=python.exe"
if defined BRL_RAD_EXPORT_PY goto external
echo rad-export: no Python 3 found. Use the package runtime, py or python on PATH. LoRA folding needs torch and safetensors. 1>&2
exit /b 9009

:package
set "BRL_RAD_EXPORT_SCRIPT=%~dp0rad-export"
set "BRL_RAD_EXPORT_PY=%~dp0..\runtime\python\python.exe"
if not exist "%BRL_RAD_EXPORT_SCRIPT%" goto repair
if not exist "%BRL_RAD_EXPORT_PY%" goto repair

:bundled
set "BRL_RAD_EXPORT_BUNDLED=1"
"%BRL_RAD_EXPORT_PY%" -I -B "%BRL_RAD_EXPORT_SCRIPT%" %*
exit /b %errorlevel%

:launcher
py.exe -3 "%BRL_RAD_EXPORT_SCRIPT%" %*
exit /b %errorlevel%

:external
"%BRL_RAD_EXPORT_PY%" "%BRL_RAD_EXPORT_SCRIPT%" %*
exit /b %errorlevel%

:repair
echo rad-export: missing rad-export or runtime\python\python.exe. Extract the complete Brilliance Full ZIP again. 1>&2
exit /b 1
