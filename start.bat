@echo off
setlocal
cd /d "%~dp0"

if not exist "%~dp0.venv\Scripts\python.exe" goto :no_venv

if "%~1"=="" goto :launch_normal

echo Starting CharacterFrames with dropped video: "%~1"
"%~dp0.venv\Scripts\python.exe" -m charframes.main "%~1"
if errorlevel 1 goto :run_failed
exit /b 0

:launch_normal
echo Starting CharacterFrames...
"%~dp0.venv\Scripts\python.exe" -m charframes.main
if errorlevel 1 goto :run_failed
exit /b 0

:no_venv
echo [ERROR] Virtual environment not found: %~dp0.venv\Scripts\python.exe
echo Please create .venv and install dependencies first.
pause
exit /b 1

:run_failed
echo.
echo [ERROR] CharacterFrames exited with an error. Check the output above.
pause
exit /b 1
