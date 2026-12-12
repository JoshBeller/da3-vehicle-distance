# Finds a KITTI raw "*_sync.zip" drive + its "*_calib.zip", extracts them outside OneDrive, renders the demo video.
param([string]$method = "median")
$ErrorActionPreference = "Continue"
$work = Join-Path $env:LOCALAPPDATA "eecs442"
$vpy = Join-Path $work "venv\Scripts\python.exe"
if (-not (Test-Path $vpy)) { Write-Host "Run RUN_ME.bat first (it installs everything)." -ForegroundColor Red; exit 1 }
$raw = Join-Path $work "raw"; New-Item -ItemType Directory -Force $raw | Out-Null
$search = @("$PSScriptRoot\..", "$env:USERPROFILE\Downloads")
$drive = Get-ChildItem -Path $search -Filter "*_drive_*_sync.zip" -ErrorAction SilentlyContinue | Select-Object -First 1
$calib = Get-ChildItem -Path $search -Filter "*_calib.zip" -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $drive -or -not $calib) {
  Write-Host "Need two zips from https://www.cvlibs.net/datasets/kitti/raw_data.php (in the eecs442 folder or Downloads):" -ForegroundColor Yellow
  Write-Host "  - a drive, e.g. 2011_09_26_drive_0009 [synced+rectified data]  -> 2011_09_26_drive_0009_sync.zip"
  Write-Host "  - its calibration                                             -> 2011_09_26_calib.zip"
  exit 0
}
$name = $drive.BaseName                                   # e.g. 2011_09_26_drive_0009_sync
$date = $name.Substring(0, 10)                            # e.g. 2011_09_26
$frames = Join-Path $raw "$date\$name\image_02\data"
if (-not (Test-Path $frames)) { Write-Host "Extracting $($drive.Name) ..."; Expand-Archive -Path $drive.FullName -DestinationPath $raw -Force }
$calFile = Join-Path $raw "$date\calib_cam_to_cam.txt"
if (-not (Test-Path $calFile)) { Write-Host "Extracting $($calib.Name) ..."; Expand-Archive -Path $calib.FullName -DestinationPath $raw -Force }
if (-not (Test-Path $frames)) { $f = Get-ChildItem $raw -Recurse -Directory | Where-Object { $_.FullName -like "*$name*image_02\data" } | Select-Object -First 1; if ($f) { $frames = $f.FullName } }
if (-not (Test-Path $calFile)) { $c = Get-ChildItem $raw -Recurse -Filter calib_cam_to_cam.txt | Select-Object -First 1; if ($c) { $calFile = $c.FullName } }
Write-Host "Frames: $frames`nCalib:  $calFile"
$out = Join-Path $work "outputs\demo_$($name -replace '_sync','').mp4"
Push-Location $work
& $vpy "$PSScriptRoot\scripts\demo_video.py" --frames $frames --calib $calFile --out $out --method $method --fps 10
Pop-Location
if ($LASTEXITCODE -eq 0) { Write-Host "`nVideo: $out" -ForegroundColor Green; Start-Process explorer.exe "/select,`"$out`"" }
else { Write-Host "Demo failed - copy this window's text to Claude" -ForegroundColor Red }
