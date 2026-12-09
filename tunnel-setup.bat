@echo off
rem Creator App: one-time setup so the phone app can reach this computer from anywhere (Cloudflare Tunnel).
rem Needs: start.bat was run once before, a free Cloudflare account, and your domain added to that account.
title Creator App - internet access setup
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run start.bat once first, then run this again.
  pause
  exit /b
)
set "HOST=%~1"
if "%HOST%"=="" set /p "HOST=Web address for the app [app.bullhead.media]: "
if "%HOST%"=="" set "HOST=app.bullhead.media"
".venv\Scripts\python.exe" -m autocut.tunnel setup %HOST%
echo.
echo If the app is running, close its black window and double-click start.bat again.
pause
