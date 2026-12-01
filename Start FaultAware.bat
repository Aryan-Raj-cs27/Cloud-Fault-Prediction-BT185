@echo off
setlocal
title FaultAware (BT-185) - Launcher
cd /d "%~dp0"

echo ==================================================
echo   FaultAware - Fault-Aware ML/DL Cloud Console
echo   BT-185 Capstone Project, IILM University
echo ==================================================
echo.

rem ---- 1. Basic checks ----
if not exist ".venv\Scripts\python.exe" (
  echo [X] Python environment not found.
  echo     First-time setup: open PowerShell here and run
  echo     powershell -ExecutionPolicy Bypass -File make.ps1 setup
  goto :fail
)
where npm >nul 2>nul
if errorlevel 1 (
  echo [X] Node.js is not installed. Install it from https://nodejs.org and try again.
  goto :fail
)
where curl >nul 2>nul
if errorlevel 1 (
  echo [X] curl not found. Windows 10 or newer is needed.
  goto :fail
)

rem ---- 2. Already running? Just open the browser ----
curl -s -o nul -m 2 http://127.0.0.1:5173/ && curl -s -o nul -m 2 http://127.0.0.1:8000/health && (
  echo FaultAware is already running. Opening the console...
  start "" http://localhost:5173
  goto :running
)

rem ---- 3. Login account ----
if not exist "secrets\auth.json" (
  echo No login account yet. Create one now ^(username: admin^).
  ".venv\Scripts\python.exe" scripts\create_user.py --username admin
  if errorlevel 1 goto :fail
)

rem ---- 4. Frontend packages (first run only) ----
if not exist "frontend\node_modules" (
  echo Installing website packages, first run only...
  pushd frontend
  call npm install
  popd
)

rem ---- 5. Start backend and frontend in their own windows ----
echo Starting the backend API...
start "FaultAware API - keep open" /min cmd /k ".venv\Scripts\python.exe -m uvicorn app.api:app --host 127.0.0.1 --port 8000"
echo Starting the web console...
start "FaultAware Console - keep open" /min cmd /k "cd /d frontend && npm run dev"

rem ---- 6. Wait until both are ready (max ~2 min) ----
echo Waiting for the models to load
set /a n=0
:wait
curl -s -o nul -m 2 http://127.0.0.1:8000/health && curl -s -o nul -m 2 http://127.0.0.1:5173/ && goto :ready
set /a n+=1
if %n% geq 120 (
  echo.
  echo [X] It did not start in time. Open the two minimised windows to see the error.
  goto :fail
)
<nul set /p "=."
timeout /t 1 /nobreak >nul
goto :wait

:ready
echo.
start "" http://localhost:5173

:running
echo.
echo ==================================================
echo   RUNNING:  http://localhost:5173
echo   Login username: admin
echo   Forgot the password? Run "Reset Login.bat".
echo ==================================================
echo.
echo Keep this window open during the demo.
echo Press any key here to STOP FaultAware.
pause >nul

echo Stopping...
for /f "tokens=5" %%p in ('netstat -ano ^| findstr /r /c:":8000 .*LISTENING" /c:":5173 .*LISTENING"') do taskkill /PID %%p /T /F >nul 2>nul
taskkill /FI "WINDOWTITLE eq FaultAware API*" /T /F >nul 2>nul
taskkill /FI "WINDOWTITLE eq FaultAware Console*" /T /F >nul 2>nul
echo Stopped.
timeout /t 2 /nobreak >nul
exit /b 0

:fail
echo.
pause
exit /b 1
