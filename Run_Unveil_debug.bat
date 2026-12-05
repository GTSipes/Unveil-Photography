@echo off
rem Starts Unveil with its console output saved to unveil_console.log (for tracking down problems).
cd /d "%~dp0"
call :find_python
%PY% Unveil.pyw %* > unveil_console.log 2>&1
exit /b

:find_python
set "PY="
if exist "setup\python_path.txt" (
    for /f "usebackq delims=" %%P in ("setup\python_path.txt") do if not defined PY set "PY="%%P""
)
if not defined PY set "PY=py -3"
exit /b
