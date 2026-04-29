@echo off
setlocal

set ROOT=%~dp0
set WEB_PORT=5173
set API_PORT=8000

echo SmartCampus student enrollment demo
echo.
for /f "usebackq delims=" %%I in (`powershell -NoProfile -Command "$ip=(Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.IPAddress -notlike '127.*' -and $_.PrefixOrigin -ne 'WellKnown' } | Select-Object -First 1 -ExpandProperty IPAddress); if ($ip) { $ip } else { 'YOUR_LAPTOP_IP' }"`) do set LAPTOP_IP=%%I

echo This starts:
echo   1. FastAPI backend on http://0.0.0.0:%API_PORT%
echo   2. Enrollment station on http://127.0.0.1:%WEB_PORT%
echo   3. Expo Go student app
echo.
echo Put this Laptop API in the phone app:
echo   http://%LAPTOP_IP%:%API_PORT%
echo.

start "SmartCampus API" /min powershell -NoExit -Command "Set-Location -LiteralPath '%ROOT%'; python -m uvicorn src.smartcampus.server:app --host 0.0.0.0 --port %API_PORT%"
timeout /t 3 /nobreak >nul

start "Enrollment Station" /min powershell -NoExit -Command "Set-Location -LiteralPath '%ROOT%web'; pnpm dev -- --host 0.0.0.0 --port %WEB_PORT%"
timeout /t 2 /nobreak >nul

start "Expo Student App" powershell -NoExit -Command "Set-Location -LiteralPath '%ROOT%student-app'; pnpm start -- --host lan"
timeout /t 2 /nobreak >nul

echo Started.
echo Keep the API, Enrollment Station, and Expo windows open while demoing.
echo Open the enrollment station manually if needed:
echo   http://127.0.0.1:%WEB_PORT%
echo.
timeout /t 8 /nobreak >nul
