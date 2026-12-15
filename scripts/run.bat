@echo off
setlocal
set SCRIPT_DIR=%~dp0
pushd "%SCRIPT_DIR%\.."

if not exist ".venv\Scripts\python.exe" (
    echo Environment not installed yet. Run powershell -ExecutionPolicy Bypass -File scripts\install.ps1 first.
    exit /b 1
)

if "%MOLMO3_LAB_HOST%"=="" set MOLMO3_LAB_HOST=127.0.0.1
if "%MOLMO3_LAB_PORT%"=="" set MOLMO3_LAB_PORT=7860

echo Starting MOLMO3 LAB on http://%MOLMO3_LAB_HOST%:%MOLMO3_LAB_PORT% ...
start "" http://%MOLMO3_LAB_HOST%:%MOLMO3_LAB_PORT%
.venv\Scripts\python.exe -m uvicorn backend.app:app --host %MOLMO3_LAB_HOST% --port %MOLMO3_LAB_PORT%
popd
