@echo off
rem Start the Neme-Anima web UI (run install_and_run.bat once first).
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
where uv >nul 2>nul || (
    echo uv was not found. Run install_and_run.bat first.
    pause
    exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
    echo The Python environment is missing. Run install_and_run.bat first.
    pause
    exit /b 1
)
uv run --no-sync neme-anima ui %*
rem "if errorlevel 1" misses native crashes: their exit codes are negative.
set RC=%ERRORLEVEL%
if not "%RC%"=="0" (
    echo.
    echo neme-anima stopped with exit code %RC%.
    echo See %USERPROFILE%\.neme-anima\logs\faulthandler.log
    pause
)
