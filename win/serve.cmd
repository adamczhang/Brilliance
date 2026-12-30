@echo off
setlocal EnableExtensions DisableDelayedExpansion
"%~dp0..\.toolchain\python\python.exe" -I -B "%~dp0engine\manage.py" serve %*
exit /b %errorlevel%
