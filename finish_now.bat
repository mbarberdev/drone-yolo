@echo off
REM Skip stage 3: evaluate stages 1-2 against the baseline, pick the best, export it (~20-30 min).
cd /d "%~dp0"
.venv\Scripts\python.exe -u scripts\pipeline.py --profile fast8h --only eval
echo.
echo Finished (exit code %errorlevel%). Results: results\SUMMARY.md and results\final\
pause
