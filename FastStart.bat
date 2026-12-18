@echo off
chcp 65001 >nul
setlocal
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"

if not exist "%~dp0.venv\Scripts\python.exe" goto :no_venv
if "%~1"=="" goto :usage

echo ============================================================
echo CharacterFrames FastStart (Auto Export + Google Drive Sync)
echo Output root: %~dp0CharacterFrames
echo ============================================================

"%~dp0.venv\Scripts\python.exe" -m charframes.cli_fast --output-dir "%~dp0CharacterFrames" --open-dir %*
set EXIT_CODE=%errorlevel%

echo.
if not "%EXIT_CODE%"=="0" (
    echo [DONE WITH ERRORS] Please review the messages above.
) else (
    echo [ALL DONE] Export finished.
)
pause
exit /b %EXIT_CODE%

:usage
echo [USAGE] Drag and drop one or more video files onto FastStart.bat
echo         to automatically extract and export keyframes without UI confirmation.
echo.
echo Output directory: %~dp0CharacterFrames
pause
exit /b 0

:no_venv
echo [ERROR] Virtual environment not found: %~dp0.venv\Scripts\python.exe
echo Please create .venv and install dependencies first.
pause
exit /b 1
