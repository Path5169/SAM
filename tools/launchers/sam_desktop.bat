@echo off
setlocal
cd /d "%~dp0..\.."
where pythonw >nul 2>nul
if %errorlevel%==0 (
    start "" pythonw "tools\launchers\sam_desktop.py"
) else (
    python "tools\launchers\sam_desktop.py"
)
exit /b 0
