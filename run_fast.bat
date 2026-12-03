@echo off
REM Shortened plan (~6 h): stage 1 ends at epoch 12, then smaller 1280px stages. Safe to re-run.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe call setup.bat
.venv\Scripts\python.exe scripts\shorten_s1.py 12
.venv\Scripts\python.exe -u scripts\pipeline.py --profile fast8h
echo.
echo Finished (exit code %errorlevel%). Log: logs\pipeline.log   Results: results\SUMMARY.md
pause
