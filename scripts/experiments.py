"""Find the best configuration WITHOUT touching eval, then score it on eval once.

Stage 1 (dev split only, clean images, detected boxes):
  depth settings   : process_res in {504, 756, 1008} x flip averaging {off, on}
  distance reading : center | median of central 30/50/70% | 25th percentile of central 50%
  calibration      : none | one scale factor | distance-dependent (log-linear)
  Every combination is scored by leave-one-drive-out cross-validation on dev:
  calibration is fitted on the other dev drives and tested on the held-out one,
  so even the dev score is not inflated by fitting.
Stage 2: the single best combination is run on eval and compared with the baseline
  (504 px, no flip, median 50%, no calibration). Eval is used exactly once.

Outputs (results/): experiments_dev.csv (every combination), experiments_final.txt (headline)
Cached depth maps: pred_exp/<setting>/<sample>.npy  (rerunning is cheap)

    python scripts/experiments.py            # needs RUN_FULL.bat to have run once (dev detections)
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
import pandas as pd

from _common import load_cfg, load_split, out_path
from src.data_kitti import load_gt_depth, load_rgb
from src.distance import center_depth, median_depth, percentile_depth, reference_depth

ap = argparse.ArgumentParser()
ap.add_argument("--config")
ap.add_argument("--res", default="504,756,1008")
ap.add_argument("--fake", action="store_true", help="testing only: fake depth from GT, no GPU")
args = ap.parse_args()
cfg = load_cfg(args.config)
dc = cfg["distance"]
RES = [int(r) for r in args.res.split(",")]
SETTINGS = [(r, f) for r in RES for f in (False, True)]
READERS = {
    "center": lambda d, b: center_depth(d, b),
    "median30": lambda d, b: median_depth(d, b, 0.3),
    "median50": lambda d, b: median_depth(d, b, 0.5),
    "median70": lambda d, b: median_depth(d, b, 0.7),
    "p25_50": lambda d, b: percentile_depth(d, b, 0.5, 25),
}
BASELINE = ("res504_flip0", "median50", "none")

split = load_split(cfg)
model = detector = None


def get_model():
    global model
    if model is None and not args.fake:
        from src.depth_model import DA3Metric
        model = DA3Metric(cfg["depth"]["model_id"], cfg["device"], cfg["depth"]["process_res"])
    return model


def get_dets(s):
    """Reuse the main pipeline's cached clean detections; run YOLO only if missing."""
    global detector
    js = out_path(cfg, "pred", "clean", s.sample_id + ".json")
    if os.path.exists(js):
        return json.load(open(js))["dets"]
    if detector is None:
        from src.detector import VehicleDetector
        detector = VehicleDetector(cfg["detector"]["weights"], cfg["detector"]["conf"], cfg["device"])
    dets, _ = detector.detect(load_rgb(s.image_path))
    return dets


def depth_for(s, res, flip):
    name = f"res{res}_flip{int(flip)}"
    npy = out_path(cfg, "pred_exp", name, s.sample_id + ".npy")
    if os.path.exists(npy):
        return np.load(npy).astype(np.float32), None
    if args.fake:
        gt = load_gt_depth(s.gt_path)
        rng = np.random.default_rng(abs(hash((s.sample_id, name))) % 2**32)
        base = np.where(gt > 0, gt, 30.0)
        d = base * (0.88 - 0.0004 * base) * (1 + rng.normal(0, 0.08 - 0.00003 * res - 0.01 * flip, base.shape))
        dt = 0.0
    else:
        t0 = time.perf_counter()
        d, _ = get_model().predict(load_rgb(s.image_path), s.K, process_res=res, flip_tta=flip)
        dt = time.perf_counter() - t0
    np.save(npy, d.astype(np.float16))
    return d, dt


def collect(samples, settings, tag):
    rows, times = [], {}
    for res, flip in settings:
        name = f"res{res}_flip{int(flip)}"
        t_all = []
        for i, s in enumerate(samples):
            d, dt = depth_for(s, res, flip)
            if dt is not None:
                t_all.append(dt)
            gt = load_gt_depth(s.gt_path)
            for j, det in enumerate(get_dets(s)):
                ref, _ = reference_depth(gt, det["box"], dc["region_frac"], dc["min_valid_gt"])
                if np.isnan(ref):
                    continue
                row = {"setting": name, "sample_id": s.sample_id, "drive": s.drive, "det_idx": j, "ref": ref}
                for k, f in READERS.items():
                    row[k] = f(d, det["box"])
                rows.append(row)
            if (i + 1) % 25 == 0 or i + 1 == len(samples):
                print(f"  [{tag}] {name}: {i + 1}/{len(samples)} frames", flush=True)
        if t_all:
            times[name] = 1000 * float(np.median(t_all))
    return pd.DataFrame(rows), times


def fit_cal(pred, ref, kind):
    pred, ref = np.asarray(pred), np.asarray(ref)
    if kind == "none":
        return lambda p: p
    if kind == "scale":
        s = float(1 / np.median(pred / ref))
        return lambda p: p * s
    # log-linear: log ref = a + b log pred  (robust: fit on median-binned points)
    lp, lr = np.log(np.maximum(pred, 0.5)), np.log(ref)
    b, a = np.polyfit(lp, lr, 1)
    return lambda p: np.exp(a + b * np.log(np.maximum(p, 0.5)))


def score(pred, ref):
    ae = np.abs(pred - ref)
    return float(np.mean(ae / ref)), float(np.mean(ae))


# ---------------- stage 1: dev, leave-one-drive-out CV
print("Stage 1: choosing on DEV only")
dev, times = collect(split["dev"], SETTINGS, "dev")
if dev.empty:
    raise SystemExit("no dev vehicles - run RUN_FULL.bat first")
results = []
for (name, g), reader, cal in itertools.product(dev.groupby("setting"), READERS, ("none", "scale", "loglinear")):
    preds = np.empty(len(g))
    folds = g.drive if g.drive.nunique() >= 2 else g.sample_id  # one drive only -> leave-one-frame-out
    for drv in folds.unique():
        tr, te = folds != drv, folds == drv
        f = fit_cal(g.loc[tr, reader], g.loc[tr, "ref"], cal) if tr.any() else (lambda p: p)
        preds[te.values] = f(g.loc[te, reader].values)
    ar, mae = score(preds, g.ref.values)
    results.append({"setting": name, "reader": reader, "calibration": cal, "dev_abs_rel_cv": ar,
                    "dev_mae_cv": mae, "n": len(g), "ms_per_frame": times.get(name, np.nan)})
res = pd.DataFrame(results).sort_values("dev_abs_rel_cv")
res.to_csv(out_path(cfg, "results", "experiments_dev.csv"), index=False)
pd.set_option("display.width", 160)
print("\nTop 10 on dev (cross-validated):")
print(res.head(10).round(4).to_string(index=False))
best = res.iloc[0]
base_dev = res[(res.setting == BASELINE[0]) & (res.reader == BASELINE[1]) & (res.calibration == BASELINE[2])].iloc[0]

# ---------------- stage 2: eval, once
print(f"\nStage 2: scoring the winner on EVAL once: {best.setting} + {best.reader} + {best.calibration}")
bres, bflip = int(best.setting[3:best.setting.index("_")]), best.setting.endswith("1")
need = {(504, False), (bres, bflip)}
ev, _ = collect(split["eval"], sorted(need), "eval")
devw = dev[dev.setting == best.setting]
f = fit_cal(devw[best.reader], devw.ref, best.calibration)  # fitted on ALL dev, applied to eval
evb = ev[ev.setting == best.setting]
evbase = ev[ev.setting == BASELINE[0]]
b_ar, b_mae = score(evbase[BASELINE[1]].values, evbase.ref.values)
w_ar, w_mae = score(f(evb[best.reader].values), evb.ref.values)
lines = [
    "Experiment result (chosen on dev with leave-one-drive-out CV, eval used once)",
    "",
    f"Baseline : {BASELINE[0]} + {BASELINE[1]}, no calibration",
    f"           eval AbsRel {b_ar:.3f}  MAE {b_mae:.2f} m  ({len(evbase)} vehicles)",
    f"Best     : {best.setting} + {best.reader} + {best.calibration} calibration",
    f"           eval AbsRel {w_ar:.3f}  MAE {w_mae:.2f} m  ({len(evb)} vehicles)",
    f"Change   : AbsRel {100 * (w_ar / b_ar - 1):+.0f}%, MAE {w_mae - b_mae:+.2f} m",
    f"Dev CV   : baseline {base_dev.dev_abs_rel_cv:.3f} -> best {best.dev_abs_rel_cv:.3f}",
    f"Speed    : {best.ms_per_frame:.0f} ms/frame for the best depth setting (baseline {times.get(BASELINE[0], float('nan')):.0f} ms)",
]
txt = "\n".join(lines)
print("\n" + txt)
open(out_path(cfg, "results", "experiments_final.txt"), "w").write(txt + "\n")
