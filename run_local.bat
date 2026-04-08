@echo off
setlocal EnableDelayedExpansion

title Universal OpenEnv Startup

echo ===================================================
echo   Universal OpenEnv - One-Click Launcher
echo ===================================================
echo.

:: 1. Check Python installation
where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not in PATH.
    pause
    exit /b 1
)

:: 2. Upgrade pip and install requirements if not done
echo [INFO] Checking environment requirements...
python -m pip install --upgrade pip >nul 2>nul
pip install -r requirements.txt >nul 2>nul
pip install -e . >nul 2>nul

:: 3. Start the Server in the background
echo [INFO] Starting FastAPI server on port 7860...
start "Universal OpenEnv Server" cmd /c "uvicorn server:app --host 0.0.0.0 --port 7860 --workers 1"

:: 4. Wait for the server to be ready
echo [INFO] Waiting for server to initialize (max 20 seconds)...
set /a attempts=0
:WAIT_LOOP
curl -s -f http://localhost:7860/health >nul 2>nul
if %errorlevel% equ 0 (
    echo [INFO] Server is online and healthy.
    goto SERVER_READY
)
set /a attempts+=1
if !attempts! geq 10 (
    echo [ERROR] Server failed to start within time limit. Check server window.
    pause
    exit /b 1
)
timeout /t 2 /nobreak >nul
goto WAIT_LOOP

:SERVER_READY

:: 5. Open the Dashboard in the default browser
echo [INFO] Opening interactive dashboard...
start http://localhost:7860/dashboard

:: 6. Check for HF_TOKEN
echo.
echo ===================================================
echo Optional: Run inference Agent locally
echo ===================================================
if not defined HF_TOKEN (
    if exist ".env" (
        echo [INFO] Loading variables from .env...
    ) else (
        echo [WARN] HF_TOKEN is not set and no .env file found.
        echo To run inference, please copy .env.template to .env and set your token.
    )
)

echo.
set /p RUN_AGENT="Do you want to run the automated inference agent now? (y/N): "
if /I "!RUN_AGENT!"=="Y" (
    echo [INFO] Starting inference.py...
    python inference.py
    pause
) else (
    echo [INFO] Skipping inference. You can explore the dashboard manually.
    echo Leave the "Universal OpenEnv Server" window open while exploring.
    pause
)
