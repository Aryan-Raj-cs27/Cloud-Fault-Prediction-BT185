@echo off
title FaultAware - Reset Login
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Python environment not found. Run make.ps1 setup first.
  pause
  exit /b 1
)
echo Set a new password for the console login (username: admin).
echo The password must be at least 12 characters. Typing is hidden.
echo.
".venv\Scripts\python.exe" scripts\create_user.py --username admin
echo.
echo If FaultAware is running, stop it and start it again with "Start FaultAware.bat".
pause
