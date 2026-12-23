@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.cmd first.
    exit /b 1
)
if not defined PULI_DIR set "PULI_DIR=%~dp0Puli"
".venv\Scripts\python.exe" -B -u "puli_app\server.py" %*
