"""Gallery of the worst vehicle-distance errors for the failure-case analysis.

Each panel: RGB crop with box + central region, predicted depth crop, LiDAR points,
and center/median/reference numbers. Helps answer *why* it failed
(background bleed at the center pixel, reflective/dark car, occlusion, far car...).

    python scripts/failure_cases.py --k 12 --method center --condition clean
"""
import argparse
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _common import load_annotations, load_cfg, load_split, out_path  # noqa: E402
from src import degrade  # noqa: E402
from src.data_kitti import load_gt_depth, load_rgb  # noqa: E402
from src.distance import central_region  # noqa: E402
from src.viz import colorize_depth  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config")
ap.add_argument("--k", type=int, default=12)
ap.add_argument("--method", default="center", choices=["center", "median"])
ap.add_argument("--condition", default="clean")
ap.add_argument("--source", default="auto", choices=["auto", "gt", "pred"],
                help="gt = annotated boxes, pred = detected boxes, auto = gt if annotations exist")
args = ap.parse_args()
cfg = load_cfg(args.config)
frac = cfg["distance"]["region_frac"]

def read(name):
    try:
        return pd.read_csv(out_path(cfg, "results", name))
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return pd.DataFrame()


source = args.source
if source == "auto":
    source = "gt" if not read("vehicles_gt.csv").empty else "pred"
df = read("vehicles_gt.csv" if source == "gt" else "vehicles_pred.csv")
if df.empty:
    raise SystemExit(f"no {source} vehicles to show")
df = df[df.condition == args.condition].copy()
df["err"] = (df[f"pred_{args.method}"] - df.ref).abs()
worst = df.sort_values("err", ascending=False).head(args.k)
samples = {s.sample_id: s for s in load_split(cfg)["eval"]}
ann = load_annotations(cfg)
cond = {c[0]: c for c in degrade.conditions(cfg["degradation"])}[args.condition]

fig, axes = plt.subplots(len(worst), 3, figsize=(10, 2.3 * len(worst)))
axes = np.atleast_2d(axes)
for row, (_, r) in zip(axes, worst.iterrows()):
    s = samples[r.sample_id]
    if source == "gt":
        box = ann[r.sample_id][int(r.box_idx)]
    else:
        box = json.load(open(out_path(cfg, "pred", args.condition, s.sample_id + ".json")))["dets"][int(r.det_idx)]["box"]
    rgb = degrade.apply(load_rgb(s.image_path), cond[1], cond[2])
    gt = load_gt_depth(s.gt_path)
    pred = np.load(out_path(cfg, "pred", args.condition, s.sample_id + ".npy")).astype(np.float32)
    x1, y1, x2, y2 = map(int, box)
    pad = int(0.4 * max(x2 - x1, y2 - y1))
    X1, Y1 = max(0, x1 - pad), max(0, y1 - pad)
    X2, Y2 = min(rgb.shape[1], x2 + pad), min(rgb.shape[0], y2 + pad)
    cy0, cy1, cx0, cx1 = central_region(box, frac, gt.shape)
    vis = rgb.copy()
    cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 255, 0), 2)
    cv2.rectangle(vis, (cx0, cy0), (cx1, cy1), (255, 0, 255), 1)
    cv2.circle(vis, ((x1 + x2) // 2, (y1 + y2) // 2), 3, (255, 0, 0), -1)
    row[0].imshow(vis[Y1:Y2, X1:X2])
    row[1].imshow(colorize_depth(pred)[Y1:Y2, X1:X2])
    g = gt[Y1:Y2, X1:X2]
    ys, xs = np.nonzero(g)
    row[2].imshow(rgb[Y1:Y2, X1:X2] // 3)
    row[2].scatter(xs, ys, c=g[ys, xs], s=2, cmap="magma_r", vmin=0, vmax=80)
    row[0].set_title(f"{r.sample_id[:31]}…", fontsize=7)
    row[1].set_title(f"center {r.pred_center:.1f}  median {r.pred_median:.1f}", fontsize=8)
    row[2].set_title(f"reference {r.ref:.1f} m  (n={int(r.n_valid)} px)", fontsize=8)
    for a in row:
        a.axis("off")
fig.tight_layout()
p = out_path(cfg, "figures", f"failures_{source}_{args.method}_{args.condition}.png")
fig.savefig(p, dpi=170)
print("wrote", p)
