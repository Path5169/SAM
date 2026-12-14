@echo off
setlocal
echo Stopping SAM backend, auth bridge, and frontend processes...
for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":8899 :3001 :5173" ^| findstr "LISTENING"') do (
    taskkill /PID %%p /T /F >nul 2>nul
)
echo SAM services stopped.
endlocal
