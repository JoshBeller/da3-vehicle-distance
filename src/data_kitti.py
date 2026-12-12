"""KITTI depth loading.

Default layout = KITTI depth "val_selection_cropped" (from data_depth_selection.zip):
    <root>/image/<drive>_image_<frame>_image_02.png
    <root>/groundtruth_depth/<drive>_groundtruth_depth_<frame>_image_02.png
    <root>/intrinsics/<drive>_image_<frame>_image_02.txt      (3x3 K, row-major)

It contains 1000 frames from several drives, which makes splitting by drive easy.
GT depth PNGs are uint16; depth_m = value / 256, value 0 = no LiDAR return.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from glob import glob

import cv2
import numpy as np

_NAME_RE = re.compile(r"^(?P<drive>\d{4}_\d{2}_\d{2}_drive_\d{4}_sync)_image_(?P<frame>\d+)_(?P<cam>image_0[23])\.png$")


@dataclass
class Sample:
    sample_id: str          # e.g. 2011_09_26_drive_0002_sync_0000000005_image_02
    drive: str
    frame: str
    image_path: str
    gt_path: str
    K: np.ndarray = field(repr=False)  # 3x3 intrinsics at ORIGINAL image resolution


def load_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_gt_depth(path: str) -> np.ndarray:
    """Return float32 depth in meters; 0 where invalid."""
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(path)
    if raw.dtype != np.uint16:
        raise ValueError(f"expected uint16 KITTI depth png, got {raw.dtype}: {path}")
    return raw.astype(np.float32) / 256.0


def load_intrinsics(path: str) -> np.ndarray:
    vals = np.loadtxt(path).reshape(-1)
    if vals.size != 9:
        raise ValueError(f"expected 9 values in {path}, got {vals.size}")
    return vals.reshape(3, 3).astype(np.float64)


def list_val_selection(root: str) -> list[Sample]:
    samples = []
    for img_path in sorted(glob(os.path.join(root, "image", "*.png"))):
        name = os.path.basename(img_path)
        m = _NAME_RE.match(name)
        if not m:
            continue
        drive, frame, cam = m["drive"], m["frame"], m["cam"]
        gt_path = os.path.join(root, "groundtruth_depth", f"{drive}_groundtruth_depth_{frame}_{cam}.png")
        k_path = os.path.join(root, "intrinsics", name.replace(".png", ".txt"))
        if not (os.path.exists(gt_path) and os.path.exists(k_path)):
            continue
        samples.append(Sample(f"{drive}_{frame}_{cam}", drive, frame, img_path, gt_path, load_intrinsics(k_path)))
    if not samples:
        raise RuntimeError(f"no KITTI samples found under {root} (expected image/, groundtruth_depth/, intrinsics/)")
    return samples


def split_by_drive(samples: list[Sample], dev_frac: float, max_images: int, seed: int) -> dict[str, list[Sample]]:
    """Assign whole drives to dev or eval so no sequence leaks across splits,
    then subsample evenly within each split so the total is <= max_images."""
    rng = np.random.default_rng(seed)
    drives = sorted({s.drive for s in samples})
    rng.shuffle(drives)
    by_drive = {d: [s for s in samples if s.drive == d] for d in drives}
    total = sum(len(v) for v in by_drive.values())
    dev, acc = [], 0
    for d in drives:  # greedy: fill dev up to dev_frac of frames
        if acc < dev_frac * total and len(dev) < len(drives) - 1:
            dev.append(d)
            acc += len(by_drive[d])
    ev = [d for d in drives if d not in dev]

    def take(ds):
        pool = [s for d in ds for s in by_drive[d]]
        return pool

    out = {"dev": take(dev), "eval": take(ev)}
    n_all = len(out["dev"]) + len(out["eval"])
    if n_all > max_images:
        scale = max_images / n_all
        for k in out:
            pool = out[k]
            n = max(1, int(round(len(pool) * scale)))
            idx = np.linspace(0, len(pool) - 1, n).round().astype(int)  # even spacing -> less near-duplicate frames
            out[k] = [pool[i] for i in sorted(set(idx))]
    return out
