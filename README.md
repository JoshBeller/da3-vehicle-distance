# Monocular Vehicle Distance Estimation with Depth Anything 3

EECS 442 final project — Joshua Beller, Wei-Wen Wang, Rohan Maxa.

How well does **DA3Metric-Large** estimate the distance to vehicles from a single
KITTI image? We compare two ways of reading distance out of the depth map
(**center pixel** vs **median of a central region**), group errors by distance,
and test robustness to **brightness reduction** and **Gaussian blur**.
No training: all models are used for inference only.

## Pipeline

```
KITTI frame + K ──► degrade (none / darker / blur) ──► DA3Metric ──► canonical depth
                                                          │   focal·out/300, focal rescaled to DA3's input size
                                                          ▼
                                       YOLO (car/bus/truck/moto) ──► boxes ──► center | median distance
                                                                                  │
                     sparse LiDAR GT ──► median of valid px in same central region ┘──► MAE, AbsRel, coverage
```

| file | what it does |
|---|---|
| `src/data_kitti.py` | loads KITTI `val_selection_cropped` (RGB, uint16 GT depth, 3×3 K); splits dev/eval **by drive** |
| `src/depth_model.py` | DA3Metric wrapper + canonical→metric conversion with resize-corrected focal length; times runtime + peak GPU memory |
| `src/detector.py` | pretrained Ultralytics YOLO, COCO vehicle classes only |
| `src/distance.py` | center / median distance, reference distance from LiDAR, proximity intervals |
| `src/degrade.py` | brightness factor and Gaussian blur (geometry unchanged → same GT) |
| `src/metrics.py` | MAE, AbsRel, RMSE, δ<1.25 at valid GT pixels only; IoU matching |
| `scripts/make_split.py` | ~400 frames, dev/eval by sequence → `outputs/split.json` |
| `scripts/annotate_boxes.py` | click-and-drag tool for the 50–100 GT vehicle boxes (only keeps boxes with ≥20 LiDAR px) |
| `scripts/run_inference.py` | caches depth + detections for every frame × condition (resumable) |
| `scripts/evaluate.py` | all CSVs: pixel metrics, per-vehicle errors (GT boxes and detected boxes), coverage, runtime |
| `scripts/make_plots.py` | report figures |
| `scripts/failure_cases.py` | gallery of worst vehicles: RGB / predicted depth / LiDAR side by side |
| `scripts/demo_video.py` | annotated driving video: boxes colored by proximity (<10 m red, 10–20 yellow, ≥20 green) + depth map |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
git clone https://github.com/ByteDance-Seed/Depth-Anything-3 && pip install -e Depth-Anything-3
pytest -q tests          # 6 tests, runs on CPU with synthetic data, ~10 s
```

Data (put under `data/`):
* **Eval frames:** KITTI depth `data_depth_selection.zip` → `data/kitti/val_selection_cropped/`
  (has `image/`, `groundtruth_depth/`, `intrinsics/`; 1000 frames across many drives).
* **Demo video:** any KITTI raw synced drive, e.g. `2011_09_26_drive_0009_sync` + `calib_cam_to_cam.txt`.

## Run order

```bash
python scripts/make_split.py
python scripts/run_inference.py --conditions clean      # quick first pass
python scripts/annotate_boxes.py --target 80            # needs a display; uses clean detections as suggestions
python scripts/run_inference.py                         # all degradations
python scripts/evaluate.py
python scripts/make_plots.py
python scripts/failure_cases.py --method center
python scripts/failure_cases.py --method median --condition bright_0.2
python scripts/demo_video.py --frames <drive>/image_02/data --calib <date>/calib_cam_to_cam.txt --out outputs/demo.mp4
```

On Great Lakes: `sbatch scripts/greatlakes_job.sbatch` (edit the account name first).
Run the annotation tool on a laptop: copy `outputs/split.json`, `outputs/pred/clean/*.json` and the KITTI images.

## Evaluation definitions (match the proposal)

* **Dense depth:** errors only at valid LiDAR pixels (0 < d ≤ 80 m).
* **Vehicle reference distance:** median of valid LiDAR depths inside the central
  `region_frac` (50%) of the box; vehicles with < 20 valid points are dropped. This is the
  visible-surface distance, not the 3D center.
* **Center method:** predicted depth at the box center pixel.
  **Median method:** median predicted depth over the same central region.
* **GT boxes** isolate depth error. **Detected boxes** evaluate the full pipeline.
* **Coverage:** fraction of annotated vehicles matched by a detection at IoU ≥ 0.5.
* Results grouped by distance bin (0–10, 10–20, 20–40, 40–80 m) and degradation level.

All settings live in `configs/default.yaml`.

## Notes / sanity checks before trusting numbers

1. Run on 5 clean frames first and check clean pixel AbsRel is roughly in the 0.05–0.15 range.
   If it is off by a constant factor, the focal conversion or `process_res` is wrong
   (`src/depth_model.py` is the only place to fix).
2. `val_selection_cropped` frames are 1216×352 crops; their `intrinsics/` files already
   account for the crop, so no extra principal-point shift is needed.
3. The DA3 API (`DepthAnything3.from_pretrained`, `.inference`, `.depth`) follows the
   official README at the time of writing; if it changes, only `src/depth_model.py` changes.
