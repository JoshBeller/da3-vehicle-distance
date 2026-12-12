"""Run DA3Metric + vehicle detector on every split frame under every degradation.

Caches to outputs/pred/<condition>/<sample_id>.npy (float16 metric depth) and
.json (detections + runtime/memory). Re-running skips cached files, so this is
safe to resume on a GPU job that got killed.

    python scripts/run_inference.py [--split eval|dev|all] [--conditions clean,blur_2]
"""
import argparse
import json
import os

import numpy as np
from tqdm import tqdm

from _common import load_cfg, load_split, out_path
from src import degrade
from src.data_kitti import load_rgb
from src.depth_model import DA3Metric
from src.detector import VehicleDetector

ap = argparse.ArgumentParser()
ap.add_argument("--config")
ap.add_argument("--split", default="all")
ap.add_argument("--conditions", default=None, help="comma list; default = all in config")
args = ap.parse_args()
cfg = load_cfg(args.config)

split = load_split(cfg)
samples = split["dev"] + split["eval"] if args.split == "all" else split[args.split]
conds = degrade.conditions(cfg["degradation"])
if args.conditions:
    keep = set(args.conditions.split(","))
    conds = [c for c in conds if c[0] in keep]

depth_model = DA3Metric(cfg["depth"]["model_id"], cfg["device"], cfg["depth"]["process_res"])
detector = VehicleDetector(cfg["detector"]["weights"], cfg["detector"]["conf"], cfg["device"])

# warm-up so the first timed frame is not dominated by CUDA init
_w = load_rgb(samples[0].image_path)
depth_model.predict(_w, samples[0].K)
detector.detect(_w)

for name, kind, level in conds:
    for s in tqdm(samples, desc=name):
        npy, js = out_path(cfg, "pred", name, s.sample_id + ".npy"), out_path(cfg, "pred", name, s.sample_id + ".json")
        if os.path.exists(npy) and os.path.exists(js):
            continue
        rgb = degrade.apply(load_rgb(s.image_path), kind, level)
        depth, stats = depth_model.predict(rgb, s.K)
        dets, det_t = detector.detect(rgb)
        stats["det_runtime_s"] = det_t
        np.save(npy, depth.astype(np.float16))
        with open(js, "w") as f:
            json.dump({"dets": dets, "stats": stats}, f)
print("done")
