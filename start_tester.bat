@echo off
rem Double-click to start the display board tester and open it in the browser.
cd /d "%~dp0"
start "" http://localhost:5000
python webapp\app.py %*
pause
