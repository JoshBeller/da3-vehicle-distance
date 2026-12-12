@echo off
REM Double-click this file. Add  full  as an argument (RUN_ME.bat full) to also run all degradations.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_and_run.ps1" %*
pause
