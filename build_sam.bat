@echo off
setlocal
title SAM - Rebuild
cd /d "%~dp0"

echo ============================================
echo   SAM - clean rebuild
echo ============================================
echo.

rem --- pick python (project venv first, else system python) ---
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=%CD%\.venv\Scripts\python.exe"
if "%PY%"=="python" if exist "venv\Scripts\python.exe" set "PY=%CD%\venv\Scripts\python.exe"
echo Using Python: %PY%
echo.

rem --- 1. stop SAM if it is running (otherwise the old exe is locked) ---
echo [1/5] Closing running SAM...
taskkill /F /IM SAM.exe >nul 2>&1
timeout /t 2 /nobreak >nul

rem --- 2. delete the previous build ---
echo [2/5] Deleting previous build...
if exist "dist\SAM.exe" copy /y "dist\SAM.exe" "dist\SAM.previous.exe" >nul
if exist "dist\SAM.exe" del /f /q "dist\SAM.exe"
if exist "dist\SAM" rmdir /s /q "dist\SAM"
if exist "build\SAM" rmdir /s /q "build\SAM"
if exist "dist\SAM.exe" (
    echo.
    echo ERROR: could not delete dist\SAM.exe - is SAM still running?
    pause
    exit /b 1
)

rem --- 3. make sure PyInstaller is available ---
echo [3/5] Checking PyInstaller...
"%PY%" -m PyInstaller --version >nul 2>&1
if errorlevel 1 (
    echo PyInstaller not found, installing...
    "%PY%" -m pip install pyinstaller
)
"%PY%" -c "import playwright" >nul 2>&1
if errorlevel 1 (
    echo Playwright not found, installing...
    "%PY%" -m pip install playwright
)
"%PY%" -c "import playwright" >nul 2>&1
if errorlevel 1 (
    echo ERROR: Playwright could not be installed. Browser control would be missing.
    pause
    exit /b 1
)
echo Building the interface...
pushd frontend
call npm run build
if errorlevel 1 (
    popd
    echo ERROR: interface build failed. Your old exe is at dist\SAM.previous.exe
    pause
    exit /b 1
)
popd

rem --- 4. build ---
echo [4/5] Building SAM.exe  ^(this takes a few minutes^)...
"%PY%" -m PyInstaller "packaging\pyinstaller\SAM.spec" --noconfirm --distpath "dist" --workpath "build"
if errorlevel 1 (
    echo.
    echo ERROR: build failed. Scroll up to see why.
    pause
    exit /b 1
)
if not exist "dist\SAM.exe" (
    echo.
    echo ERROR: build finished but dist\SAM.exe was not created.
    pause
    exit /b 1
)

rem --- 5. desktop shortcut ---
echo [5/5] Creating desktop shortcut...
set "EXE=%CD%\dist\SAM.exe"
set "ICO=%CD%\packaging\sam_icon.ico"
set "WD=%CD%\dist"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$d=[Environment]::GetFolderPath('Desktop'); $s=(New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $d 'SAM.lnk')); $s.TargetPath='%EXE%'; $s.WorkingDirectory='%WD%'; $s.IconLocation='%ICO%'; $s.Description='SAM - Personal AI Companion'; $s.Save()"
if errorlevel 1 (
    echo WARNING: could not create the desktop shortcut.
) else (
    echo Shortcut "SAM" created on your Desktop.
)

echo.
echo ============================================
echo   Done: %EXE%
echo ============================================
pause
endlocal
