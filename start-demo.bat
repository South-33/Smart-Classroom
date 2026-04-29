@echo off
setlocal

set ROOT=%~dp0
set WEB_PORT=5173
set API_PORT=8000

echo SmartCampus student enrollment demo
echo.
echo This starts:
echo   1. FastAPI backend on http://0.0.0.0:%API_PORT%
echo   2. Enrollment station on http://127.0.0.1:%WEB_PORT%
echo   3. Expo Go student app
echo.
echo Use your laptop Wi-Fi IPv4 in the phone app, for example:
echo   http://YOUR_LAPTOP_IP:%API_PORT%
echo.

start "SmartCampus API" powershell -NoExit -Command "Set-Location -LiteralPath '%ROOT%'; python -m uvicorn src.smartcampus.server:app --host 0.0.0.0 --port %API_PORT%"
timeout /t 3 /nobreak >nul

start "Enrollment Station" powershell -NoExit -Command "Set-Location -LiteralPath '%ROOT%web'; pnpm dev -- --host 0.0.0.0 --port %WEB_PORT%"
timeout /t 2 /nobreak >nul

start "Expo Student App" powershell -NoExit -Command "Set-Location -LiteralPath '%ROOT%student-app'; pnpm start -- --host lan"
timeout /t 2 /nobreak >nul

start "" "http://127.0.0.1:%WEB_PORT%"

echo Started. Keep the three command windows open while demoing.
echo.
pause
