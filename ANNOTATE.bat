@echo off
REM Draw ~80 ground-truth vehicle boxes (run after RUN_ME.bat finished once).
set "KITTI_ROOT=%LOCALAPPDATA%\eecs442\data\depth_selection\val_selection_cropped"
set "OUT_DIR=%LOCALAPPDATA%\eecs442\outputs"
set "ANN_PATH=%LOCALAPPDATA%\eecs442\annotations\vehicles.json"
cd /d "%LOCALAPPDATA%\eecs442"
"%LOCALAPPDATA%\eecs442\venv\Scripts\python.exe" "%~dp0scripts\annotate_boxes.py" --target 80
pause
