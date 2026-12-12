@echo off
REM Everything: all brightness/blur conditions, dev split, calibration, failure gallery (~10 min).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_and_run.ps1" full
pause
