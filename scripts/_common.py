import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def load_cfg(path=None):
    with open(path or os.path.join(ROOT, "configs", "default.yaml")) as f:
        cfg = yaml.safe_load(f)
    # env overrides so big data/outputs can live outside synced folders (e.g. OneDrive)
    if os.environ.get("KITTI_ROOT"):
        cfg["data"]["kitti_root"] = os.environ["KITTI_ROOT"]
    if os.environ.get("OUT_DIR"):
        cfg["out_dir"] = os.environ["OUT_DIR"]
    return cfg


def out_path(cfg, *parts):
    p = os.path.join(cfg["out_dir"], *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def load_split(cfg):
    """Returns {'dev': [Sample...], 'eval': [Sample...]} from outputs/split.json."""
    from src.data_kitti import Sample, load_intrinsics  # noqa
    import numpy as np
    with open(out_path(cfg, "split.json")) as f:
        raw = json.load(f)
    return {k: [Sample(d["sample_id"], d["drive"], d["frame"], d["image_path"], d["gt_path"], np.array(d["K"]))
                for d in v] for k, v in raw.items()}


def annotations_path():
    return os.environ.get("ANN_PATH") or os.path.join(ROOT, "annotations", "vehicles.json")


def load_annotations(cfg):
    p = annotations_path()
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        return json.load(f)
