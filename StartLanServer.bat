@echo off
chcp 65001 >nul
setlocal
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"

if not exist "%~dp0.venv\Scripts\python.exe" goto :no_venv

set PORT=8765
if not "%~1"=="" set PORT=%~1

echo Starting CharacterFrames LAN Server on port %PORT%...
"%~dp0.venv\Scripts\python.exe" -m charframes.server.run --port %PORT%
if errorlevel 1 goto :run_failed
exit /b 0

:no_venv
echo [ERROR] Virtual environment not found: %~dp0.venv\Scripts\python.exe
pause
exit /b 1

:run_failed
echo.
echo [ERROR] LAN Server exited with an error. Check the output above.
pause
exit /b 1
