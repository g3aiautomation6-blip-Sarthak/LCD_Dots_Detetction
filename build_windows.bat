@echo off
rem Build the Windows program:  dist\DisplayTester\DisplayTester.exe
rem Needs Python 3.9+ on this PC. Run from this folder (double-click works).
cd /d "%~dp0"
python -m pip install -r requirements.txt pyinstaller || goto :error
python -m PyInstaller --noconfirm --clean DisplayTester.spec || goto :error
echo.
echo Done:  dist\DisplayTester\DisplayTester.exe
echo Copy the whole dist\DisplayTester folder to the test PC and double-click DisplayTester.exe
pause
exit /b 0
:error
echo.
echo BUILD FAILED - see the messages above.
pause
exit /b 1
