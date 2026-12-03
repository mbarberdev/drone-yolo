@echo off
REM Double-click (or run from a terminal) to set up and run the whole pipeline.
REM   run_all.bat                   full training (~1 day on an RTX 40-series GPU)
REM   run_all.bat --profile quick   a few-hour end-to-end check
REM Safe to close and re-run: finished steps are skipped and training resumes from the last epoch.
cd /d "%~dp0"
call setup.bat
if errorlevel 1 (
  echo Setup failed. See logs\setup.log
  pause
  exit /b 1
)
.venv\Scripts\python.exe -u scripts\pipeline.py %*
echo.
echo Finished (exit code %errorlevel%). Log: logs\pipeline.log   Results: results\SUMMARY.md
pause
