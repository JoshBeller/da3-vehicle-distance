@echo off
REM Tries resolution x flip averaging x box reading x calibration, chooses on DEV, scores the winner on EVAL once.
REM Run RUN_FULL.bat first. Takes ~10-15 min the first time.
set "KITTI_ROOT=%LOCALAPPDATA%\eecs442\data\depth_selection\val_selection_cropped"
set "OUT_DIR=%LOCALAPPDATA%\eecs442\outputs"
set "ANN_PATH=%LOCALAPPDATA%\eecs442\annotations\vehicles.json"
cd /d "%LOCALAPPDATA%\eecs442"
"%LOCALAPPDATA%\eecs442\venv\Scripts\python.exe" "%~dp0scripts\experiments.py" %*
echo.
echo Results: %LOCALAPPDATA%\eecs442\outputs\results\experiments_final.txt
pause
