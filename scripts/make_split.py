"""Pick ~300-500 KITTI frames and split dev/eval by driving sequence.

    python scripts/make_split.py [--config configs/default.yaml]
"""
import argparse
import json
from collections import Counter

from _common import load_cfg, out_path
from src.data_kitti import list_val_selection, split_by_drive

ap = argparse.ArgumentParser()
ap.add_argument("--config")
args = ap.parse_args()
cfg = load_cfg(args.config)
d = cfg["data"]

samples = list_val_selection(d["kitti_root"])
split = split_by_drive(samples, d["dev_frac"], d["max_images"], d["seed"])
out = {k: [{"sample_id": s.sample_id, "drive": s.drive, "frame": s.frame, "image_path": s.image_path,
            "gt_path": s.gt_path, "K": s.K.tolist()} for s in v] for k, v in split.items()}
with open(out_path(cfg, "split.json"), "w") as f:
    json.dump(out, f, indent=1)

for k, v in split.items():
    print(f"{k}: {len(v)} frames from drives {dict(Counter(s.drive for s in v))}")
assert not ({s.drive for s in split["dev"]} & {s.drive for s in split["eval"]}), "drive leak!"
