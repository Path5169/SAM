@echo off
setlocal
cd /d "%~dp0..\.."
title SAM Launcher
where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python was not found on PATH.
    pause
    exit /b 1
)
python tools\launchers\start_sam.py
set "SAM_EXIT=%errorlevel%"
if not "%SAM_EXIT%"=="0" echo [ERROR] SAM launcher exited with code %SAM_EXIT%.
echo.
pause
exit /b %SAM_EXIT%
