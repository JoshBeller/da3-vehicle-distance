# EECS 442 DA3 project: one-shot setup + run on Windows with an NVIDIA GPU.
# Safe to re-run: every step skips work that is already done.
param([string]$mode = "clean")
$ErrorActionPreference = "Continue"  # native tools write warnings to stderr; we check exit codes instead
Set-Location $PSScriptRoot
Start-Transcript -Path "$PSScriptRoot\run_log.txt" -Append | Out-Null
function Step($m) { Write-Host "`n=== $m ===" -ForegroundColor Cyan }

Step "1/7 Checking GPU and Python"
$gpu = $null
try { $gpu = (& nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) } catch {}
if ($gpu) { Write-Host "GPU: $gpu" } else { Write-Host "No NVIDIA GPU found (nvidia-smi missing). Will run CPU tests only." -ForegroundColor Yellow }
$py = $null
foreach ($v in @("-3.11", "-3.12", "-3.10")) { try { & py $v -c "import sys" 2>$null; if ($LASTEXITCODE -eq 0) { $py = @("py", $v); break } } catch {} }
if (-not $py) { try { & python -c "import sys; assert (3,10)<=sys.version_info[:2]<=(3,12)" 2>$null; if ($LASTEXITCODE -eq 0) { $py = @("python") } } catch {} }
if (-not $py) {
  Write-Host "Python 3.10-3.12 not found. Installing Python 3.11 with winget..." -ForegroundColor Yellow
  winget install -e --id Python.Python.3.11 --accept-package-agreements --accept-source-agreements
  $py = @("py", "-3.11")
}
Write-Host "Python: $($py -join ' ')"

# Big stuff lives OUTSIDE OneDrive: venv, KITTI data, cached predictions
$work = Join-Path $env:LOCALAPPDATA "eecs442"
New-Item -ItemType Directory -Force $work | Out-Null
$venv = Join-Path $work "venv"
$env:KITTI_ROOT = Join-Path $work "data\depth_selection\val_selection_cropped"
$env:OUT_DIR = Join-Path $work "outputs"
$env:ANN_PATH = Join-Path $work "annotations\vehicles.json"
Write-Host "Local work folder (not synced): $work"

Step "2/7 Creating virtual environment"
$vpy = Join-Path $venv "Scripts\python.exe"
if (-not (Test-Path $vpy)) {
  if (Test-Path $venv) { Remove-Item -Recurse -Force $venv }
  & $py[0] @($py | Select-Object -Skip 1) -m venv $venv
}
if (-not (Test-Path $vpy)) {
  $direct = Join-Path $env:LOCALAPPDATA "Programs\Python\Python311\python.exe"
  if (Test-Path $direct) { Write-Host "Retrying with $direct"; if (Test-Path $venv) { Remove-Item -Recurse -Force $venv }; & $direct -m venv $venv }
}
if (-not (Test-Path $vpy)) { Write-Host "Could not create the Python environment - tell Claude to read run_log.txt" -ForegroundColor Red; Stop-Transcript | Out-Null; exit 1 }
& $vpy -m pip install --upgrade pip -q

Step "3/7 Installing PyTorch, Depth Anything 3, YOLO (first run: ~5-10 min)"
& $vpy -c "import torch" 2>$null
if ($LASTEXITCODE -ne 0) {
  if ($gpu) { & $vpy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 }
  else      { & $vpy -m pip install torch torchvision }
}
& $vpy -m pip install -q -r requirements.txt
& $vpy -c "import depth_anything_3" 2>$null
if ($LASTEXITCODE -ne 0) { & $vpy -m pip install "https://github.com/ByteDance-Seed/Depth-Anything-3/archive/refs/heads/main.zip" }
# packages DA3 imports but does not list in its requirements
& $vpy -m pip install -q addict scipy scikit-learn pydantic
& $vpy -c "from depth_anything_3.api import DepthAnything3; print('Depth Anything 3 import OK')"
if ($LASTEXITCODE -ne 0) { Write-Host "Depth Anything 3 still fails to import - tell Claude to read run_log.txt" -ForegroundColor Red; Stop-Transcript | Out-Null; exit 1 }
& $vpy -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"

Step "4/7 Running code tests"
& $vpy -m pytest -q -p no:cacheprovider tests
if ($LASTEXITCODE -ne 0) { Write-Host "Tests failed - tell Claude to read run_log.txt" -ForegroundColor Red; Stop-Transcript | Out-Null; exit 1 }

Step "5/7 Finding KITTI data"
$sel = $env:KITTI_ROOT
if (-not (Test-Path "$sel\image")) {
  $zip = Get-ChildItem -Path "$PSScriptRoot\..", "$env:USERPROFILE\Downloads" -Filter "data_depth_selection*.zip" -ErrorAction SilentlyContinue | Select-Object -First 1
  if (-not $zip) {
    Write-Host "data_depth_selection.zip not found in the eecs442 folder or Downloads." -ForegroundColor Yellow
    Write-Host "Download it from https://www.cvlibs.net/datasets/kitti/eval_depth.php?benchmark=depth_prediction (needs a free account), then run this again."
    Stop-Transcript | Out-Null; exit 0
  }
  Write-Host "Extracting $($zip.FullName) (a few minutes)..."
  $dataDir = Join-Path $work "data"
  New-Item -ItemType Directory -Force $dataDir | Out-Null
  Expand-Archive -Path $zip.FullName -DestinationPath $dataDir -Force
  if (-not (Test-Path "$sel\image")) { $found = Get-ChildItem $dataDir -Recurse -Directory -Filter val_selection_cropped | Select-Object -First 1; if ($found) { $env:KITTI_ROOT = $found.FullName; $sel = $found.FullName } }
}
Write-Host "KITTI frames:" (Get-ChildItem "$sel\image").Count

if (-not $gpu) { Write-Host "No GPU: stopping before inference." -ForegroundColor Yellow; Stop-Transcript | Out-Null; exit 0 }

Step "6/7 Inference (cached + resumable; Ctrl+C is safe)"
# run from the local work folder so downloaded model weights are written outside Documents/OneDrive
Push-Location $work
& $vpy $PSScriptRoot\scripts\make_split.py
& $vpy $PSScriptRoot\scripts\run_inference.py --split eval --conditions clean
if ($LASTEXITCODE -ne 0) { Write-Host "Inference failed - tell Claude to read run_log.txt" -ForegroundColor Red; Stop-Transcript | Out-Null; exit 1 }
if ($mode -eq "full") {
  Write-Host "Running brightness + blur conditions on eval..."
  & $vpy $PSScriptRoot\scripts\run_inference.py --split eval
  Write-Host "Running clean dev frames (for calibration)..."
  & $vpy $PSScriptRoot\scripts\run_inference.py --split dev --conditions clean
}

Step "7/7 Evaluation + figures"
& $vpy $PSScriptRoot\scripts\evaluate.py
& $vpy $PSScriptRoot\scripts\make_plots.py
if ($mode -eq "full") {
  Step "Extra: calibration + failure gallery"
  & $vpy $PSScriptRoot\scripts\calibrate.py
  & $vpy $PSScriptRoot\scripts\failure_cases.py --method median --condition clean
  & $vpy $PSScriptRoot\scripts\failure_cases.py --method center --condition clean
  & $vpy $PSScriptRoot\scripts\failure_cases.py --method median --condition bright_0.2
}
Pop-Location
Write-Host "`nResults and figures are in: $env:OUT_DIR" -ForegroundColor Green
Write-Host "Done. Log: run_log.txt" -ForegroundColor Green
Write-Host "Next: ANNOTATE.bat (draw ~80 vehicle boxes), then RUN_FULL.bat. Demo video: DEMO.bat"
Stop-Transcript | Out-Null
