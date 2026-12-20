@echo off
rem Brilliance: tekken-to-hf makes the HuggingFace tokenizer.json (and tokenizer_config.json) that
rem rad-convert --tokenizer reads from a Mistral release's tekken.json (NemoChonk Nano and the other
rem v13/v15 Tekken models). It runs tools/tekken_to_hf.py, installed as
rem ..\libexec\brilliance\tekken_to_hf.py, which needs only Python's standard library.
rem The package's own Python (..\runtime\python) runs it, isolated (-I) so no other Python's
rem packages or settings reach it; a tree without one (a source install) uses the py launcher,
rem else python on PATH.
rem usage: tekken-to-hf.cmd TEKKEN_JSON OUT_DIR [--chat-template FILE]
rem The exit status is the script's. No parenthesised block around the run: %errorlevel% inside
rem one is read when the block is parsed (see rad-export.cmd).
setlocal
set "BRL_TEKKEN_PY="
if exist "%~dp0..\runtime\python\python.exe" set "BRL_TEKKEN_PY="%~dp0..\runtime\python\python.exe" -I"
if not defined BRL_TEKKEN_PY where py >nul 2>nul && set "BRL_TEKKEN_PY=py -3"
if not defined BRL_TEKKEN_PY where python >nul 2>nul && set "BRL_TEKKEN_PY=python"
if not defined BRL_TEKKEN_PY echo tekken-to-hf: no Python 3 found (neither the package's runtime\python, the py launcher nor python on PATH) 1>&2
if not defined BRL_TEKKEN_PY exit /b 9009
%BRL_TEKKEN_PY% "%~dp0..\libexec\brilliance\tekken_to_hf.py" %*
exit /b %errorlevel%
