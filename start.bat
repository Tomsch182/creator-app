@echo off
rem Creator App: double-click to start. First run installs what it needs (a few minutes).
title Creator App
cd /d "%~dp0"

set "PY="
py -3 -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>nul && set "PY=py -3"
if not defined PY python -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>nul && set "PY=python"
if not defined PY (
  echo Installing Python ^(one time^)...
  winget install -e --id Python.Python.3.12 --scope user --accept-source-agreements --accept-package-agreements
  echo.
  echo Python is installed. Close this window and double-click start.bat again.
  pause
  exit /b
)

where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo Installing ffmpeg, the video tool ^(one time^)...
  winget install -e --id Gyan.FFmpeg --accept-source-agreements --accept-package-agreements
  echo.
  echo ffmpeg is installed. Close this window and double-click start.bat again.
  pause
  exit /b
)

if not exist ".venv\Scripts\python.exe" (
  echo Setting up the app ^(one time^)...
  %PY% -m venv .venv || goto :failed
)
echo Checking the app's parts are installed...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -q -r requirements.txt || goto :failed

rem An NVIDIA graphics card makes transcribing several times faster. Its CUDA libraries come as Python packages
rem (about 1 GB, one time). Without a card, or if this fails, everything still runs on the processor.
where nvidia-smi >nul 2>nul
if not errorlevel 1 (
  ".venv\Scripts\python.exe" -c "import nvidia.cublas, nvidia.cudnn" >nul 2>nul || (
    echo Found an NVIDIA graphics card. Installing what is needed to use it ^(one time, about 1 GB^)...
    ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -q nvidia-cublas-cu12 "nvidia-cudnn-cu12>=9,<10" || echo Could not install the graphics card parts; using the processor instead.
  )
)

rem Stop an older copy of the app that is still running, so the updated code is used.
for /f "tokens=5" %%p in ('netstat -ano ^| findstr /r /c:":8765 .*LISTENING"') do (
  echo Stopping the copy of the app that was already running...
  taskkill /PID %%p /F >nul 2>nul
)

".venv\Scripts\python.exe" -m autocut.server --lan
pause
exit /b

:failed
echo.
echo Something went wrong while setting up. Copy the text above and send it to Claude.
pause
