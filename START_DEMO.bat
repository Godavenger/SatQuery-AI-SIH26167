@echo off
setlocal
cd /d "%~dp0"
echo SatQuery AI -- local demo
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" scripts\serve.py
) else (
    python scripts\serve.py
)
if errorlevel 1 (
    echo.
    echo Setup instructions are in README.md. The server could not start.
    pause
)
