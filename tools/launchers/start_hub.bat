@echo off
setlocal EnableExtensions
cd /d "%~dp0..\.."
title SAM Hub

echo ============================================
echo   SAM Hub
echo ============================================
echo.

where python >nul 2>nul || (echo [ERROR] Python not found. & pause & exit /b 1)

python -c "import websockets,flet" >nul 2>nul
if errorlevel 1 (
    echo Checking Hub dependencies...
    python -m pip install websockets "flet==0.85.3"
    if errorlevel 1 (echo [ERROR] Could not install Hub dependencies. & pause & exit /b 1)
)

echo Starting Hub dashboard...
python tools\ui\main_hub.py
if errorlevel 1 echo [ERROR] Hub exited with code %errorlevel%.
pause
endlocal
