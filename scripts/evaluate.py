"""Compute all numbers for the report from cached predictions.

Outputs (outputs/results/):
  pixel_metrics.csv      dense depth error at valid LiDAR pixels, per condition x distance bin
  vehicles_gt.csv        one row per annotated vehicle x condition (isolates depth error)
  vehicles_pred.csv      one row per detected vehicle with valid reference x condition (full pipeline)
  vehicle_summary.csv    MAE / AbsRel per box source x method (center|median) x condition x bin
  coverage.csv           detection coverage of annotated vehicles per condition x bin
  runtime.json           mean/median runtime and peak GPU memory

    python scripts/evaluate.py [--split eval]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from _common import load_annotations, load_cfg, load_split, out_path
from src import degrade
from src.data_kitti import load_gt_depth
from src.distance import reference_depth, vehicle_distances
from src.metrics import binned_pixel_sums, distance_bin, match_boxes, valid_mask

ap = argparse.ArgumentParser()
ap.add_argument("--config")
ap.add_argument("--split", default="eval")
args = ap.parse_args()
cfg = load_cfg(args.config)
dc, max_d = cfg["distance"], cfg["depth"]["max_depth"]
bins = dc["bins"]

samples = load_split(cfg)[args.split]
ann = load_annotations(cfg)
conds = degrade.conditions(cfg["degradation"])

pix_rows, veh_gt, veh_pred, cov_rows, stats = [], [], [], [], []
for cname, kind, level in conds:
    acc = {}
    for s in samples:
        npy = out_path(cfg, "pred", cname, s.sample_id + ".npy")
        if not os.path.exists(npy):
            continue
        pred = np.load(npy).astype(np.float32)
        meta = json.load(open(npy.replace(".npy", ".json")))
        stats.append({"condition": cname, **meta["stats"]})
        gt = load_gt_depth(s.gt_path)
        mask = valid_mask(gt, max_d)

        # ---- dense pixel metrics, accumulated as sums so aggregation is exact
        for b, v in {**binned_pixel_sums(pred, gt, mask, [0, max_d]), **binned_pixel_sums(pred, gt, mask, bins)}.items():
            a = acc.setdefault(b, [0, 0.0, 0.0])
            a[0] += v["n"]; a[1] += v["sum_ae"]; a[2] += v["sum_rel"]

        common = {"condition": cname, "kind": kind, "level": level, "sample_id": s.sample_id}
        # ---- annotated (GT) boxes: depth error only
        gt_boxes = ann.get(s.sample_id, [])
        pred_boxes = [d["box"] for d in meta["dets"]]
        matches = match_boxes(gt_boxes, pred_boxes, dc["iou_match"])
        for i, box in enumerate(gt_boxes):
            ref, nv = reference_depth(gt, box, dc["region_frac"], dc["min_valid_gt"])
            if np.isnan(ref):
                continue
            dist = vehicle_distances(pred, box, dc["region_frac"])
            veh_gt.append({**common, "box_idx": i, "ref": ref, "n_valid": nv, "bin": distance_bin(ref, bins),
                           "pred_center": dist["center"], "pred_median": dist["median"],
                           "detected": matches[i] is not None})
        # ---- detected boxes: full pipeline
        for j, det in enumerate(meta["dets"]):
            ref, nv = reference_depth(gt, det["box"], dc["region_frac"], dc["min_valid_gt"])
            if np.isnan(ref):
                continue
            dist = vehicle_distances(pred, det["box"], dc["region_frac"])
            veh_pred.append({**common, "det_idx": j, "cls": det["cls"], "score": det["score"], "ref": ref, "n_valid": nv,
                             "bin": distance_bin(ref, bins), "pred_center": dist["center"], "pred_median": dist["median"]})
    for b, (n, sae, srel) in acc.items():
        pix_rows.append({"condition": cname, "kind": kind, "level": level, "bin": b, "n_px": n,
                         "mae": sae / n if n else np.nan, "abs_rel": srel / n if n else np.nan})

res = lambda name: out_path(cfg, "results", name)  # noqa: E731
pd.DataFrame(pix_rows).to_csv(res("pixel_metrics.csv"), index=False)
gdf, pdf_ = pd.DataFrame(veh_gt), pd.DataFrame(veh_pred)
gdf.to_csv(res("vehicles_gt.csv"), index=False)
pdf_.to_csv(res("vehicles_pred.csv"), index=False)


def summarize(df, source):
    rows = []
    if df.empty:
        return rows
    for method in ("center", "median"):
        err = (df[f"pred_{method}"] - df["ref"]).abs()
        df = df.assign(ae=err, rel=err / df["ref"])
        for (c, k, l), g in df.groupby(["condition", "kind", "level"]):
            for b, gg in [("all", g)] + list(g.groupby("bin")):
                rows.append({"source": source, "method": method, "condition": c, "kind": k, "level": l, "bin": b,
                             "n": len(gg), "mae": gg.ae.mean(), "abs_rel": gg.rel.mean(), "median_ae": gg.ae.median()})
    return rows


summary = pd.DataFrame(summarize(gdf, "gt_boxes") + summarize(pdf_, "pred_boxes"))
summary.to_csv(res("vehicle_summary.csv"), index=False)

if not gdf.empty:
    for (c, k, l), g in gdf.groupby(["condition", "kind", "level"]):
        for b, gg in [("all", g)] + list(g.groupby("bin")):
            cov_rows.append({"condition": c, "kind": k, "level": l, "bin": b, "n_gt": len(gg),
                             "n_detected": int(gg.detected.sum()), "coverage": gg.detected.mean()})
pd.DataFrame(cov_rows).to_csv(res("coverage.csv"), index=False)

st = pd.DataFrame(stats)
rt = {}
if not st.empty:
    rt = {"frames": len(st), "depth_runtime_ms_mean": 1e3 * st.runtime_s.mean(),
          "depth_runtime_ms_median": 1e3 * st.runtime_s.median(),
          "det_runtime_ms_mean": 1e3 * st.det_runtime_s.mean() if "det_runtime_s" in st else None,
          "peak_gpu_mem_mb_max": st.peak_mem_mb.max() if "peak_mem_mb" in st else None}
rt = {k: (None if v is None else float(v)) for k, v in rt.items()}
json.dump(rt, open(res("runtime.json"), "w"), indent=2)

# ---- console headline
pd.set_option("display.width", 160)
if not summary.empty:
    clean = summary[(summary.condition == "clean")]
    print("\nVehicle distance error, clean images:")
    print(clean.pivot_table(index=["source", "bin"], columns="method", values=["mae", "abs_rel", "n"]).round(3))
print("\nRuntime:", json.dumps(rt, indent=1))
