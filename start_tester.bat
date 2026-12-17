@echo off
rem Double-click to start the display board tester (it opens the browser by itself).
cd /d "%~dp0"
python webapp\app.py %*
pause
