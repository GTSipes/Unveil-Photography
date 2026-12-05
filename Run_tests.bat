@echo off
cd /d "%~dp0"
echo Running the Unveil self-test (your photos and settings are not touched)...
call :find_python
%PY% tests\run_tests.py %*
echo.
echo Results are also in tests\last_results.txt
pause
exit /b

:find_python
set "PY="
if exist "setup\python_path.txt" (
    for /f "usebackq delims=" %%P in ("setup\python_path.txt") do if not defined PY set "PY="%%P""
)
if not defined PY set "PY=py -3"
exit /b
