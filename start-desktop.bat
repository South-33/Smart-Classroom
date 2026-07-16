@echo off
setlocal

set "PROJECT_DIR=%~dp0"
set "VENV_PYTHON=%PROJECT_DIR%.venv\Scripts\python.exe"

if not exist "%VENV_PYTHON%" (
  echo SmartCampus laptop environment is missing: "%VENV_PYTHON%"
  echo Create it with a GPU-capable Python, then install the project extras.
  exit /b 1
)

cd /d "%PROJECT_DIR%"
"%VENV_PYTHON%" -m smartcampus.desktop %*
