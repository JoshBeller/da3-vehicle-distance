@echo off
REM Builds the annotated demo video from a KITTI raw drive. Put the drive zip + calib zip in the eecs442 folder or Downloads first.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0demo.ps1" %*
pause
