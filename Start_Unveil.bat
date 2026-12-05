@echo off
rem Starts Unveil without a console window (the Start menu / desktop shortcut does the same).
cd /d "%~dp0"
set "PYW="
if exist "setup\python_path.txt" (
    for /f "usebackq skip=1 delims=" %%P in ("setup\python_path.txt") do if not defined PYW set "PYW=%%P"
)
if defined PYW if exist "%PYW%" (
    start "" "%PYW%" "%~dp0Unveil.pyw" %*
    exit /b
)
where pyw >nul 2>&1 && (start "" pyw -3 "%~dp0Unveil.pyw" %* & exit /b)
where pythonw >nul 2>&1 && (start "" pythonw "%~dp0Unveil.pyw" %* & exit /b)
echo Python wasn't found - double-click Install.bat first.
pause
