"""Honest scale calibration: fit ONE factor on the dev split, report its effect on eval.

DA3 consistently places vehicles too close on KITTI. A single multiplicative factor
s = 1 / median(pred / ref) is fitted on DEV detected vehicles only (clean images),
then applied unchanged to EVAL vehicles. Writes results/calibration.txt + .csv.

    python scripts/calibrate.py
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from _common import load_cfg, load_split, out_path
from src.data_kitti import load_gt_depth
from src.distance import reference_depth, vehicle_distances

ap = argparse.ArgumentParser()
ap.add_argument("--config")
args = ap.parse_args()
cfg = load_cfg(args.config)
dc = cfg["distance"]


def vehicles(samples, cond="clean"):
    rows = []
    for s in samples:
        npy = out_path(cfg, "pred", cond, s.sample_id + ".npy")
        if not os.path.exists(npy):
            continue
        pred = np.load(npy).astype(np.float32)
        gt = load_gt_depth(s.gt_path)
        for det in json.load(open(npy.replace(".npy", ".json")))["dets"]:
            ref, _ = reference_depth(gt, det["box"], dc["region_frac"], dc["min_valid_gt"])
            if np.isnan(ref):
                continue
            d = vehicle_distances(pred, det["box"], dc["region_frac"])
            rows.append({"sample_id": s.sample_id, "ref": ref, "center": d["center"], "median": d["median"]})
    return pd.DataFrame(rows)


split = load_split(cfg)
dev, ev = vehicles(split["dev"]), vehicles(split["eval"])
if dev.empty:
    raise SystemExit("no dev predictions found - run: run_inference.py --split dev --conditions clean")

lines, rows = [], []
lines.append(f"Scale calibration fitted on DEV ({len(dev)} vehicles, {dev.sample_id.nunique()} frames), "
             f"evaluated on EVAL ({len(ev)} vehicles). Clean images, detected boxes.\n")
for m in ("center", "median"):
    s = float(1.0 / np.median(dev[m] / dev.ref))
    for name, pred in (("raw", ev[m]), ("calibrated", ev[m] * s)):
        ae = (pred - ev.ref).abs()
        rows.append({"method": m, "scale": s, "version": name, "n": len(ev), "mae": ae.mean(),
                     "abs_rel": (ae / ev.ref).mean(), "frac_under": float((pred < ev.ref).mean())})
    raw, cal = rows[-2], rows[-1]
    lines.append(f"{m:6s}: scale fitted on dev = x{s:.3f}")
    lines.append(f"        eval AbsRel {raw['abs_rel']:.3f} -> {cal['abs_rel']:.3f} "
                 f"({100 * (1 - cal['abs_rel'] / raw['abs_rel']):.0f}% lower), "
                 f"MAE {raw['mae']:.2f} m -> {cal['mae']:.2f} m, "
                 f"underestimated {100 * raw['frac_under']:.0f}% -> {100 * cal['frac_under']:.0f}%")
txt = "\n".join(lines)
print(txt)
open(out_path(cfg, "results", "calibration.txt"), "w").write(txt + "\n")
pd.DataFrame(rows).to_csv(out_path(cfg, "results", "calibration.csv"), index=False)
