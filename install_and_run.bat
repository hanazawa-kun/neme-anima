@echo off
rem Neme-Anima one-click installer + launcher for native Windows 11.
rem Double-click this file. It runs install_and_run.ps1 with a process-local
rem execution-policy bypass (nothing system-wide is changed).
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_and_run.ps1" %*
set RC=%ERRORLEVEL%
if not "%RC%"=="0" (
    echo.
    echo The installer stopped with exit code %RC%. Scroll up to see why.
)
pause
exit /b %RC%
