"""Vehicle distance extraction from a dense depth map.

Two methods (the comparison in the proposal):
  * center : depth at the bounding-box center pixel
  * median : median depth inside a central sub-region of the box

Reference distance (from sparse LiDAR GT) is the median of *valid* GT pixels in
that same central region, so prediction and reference describe the same
visible vehicle surface, not the 3D center of the car.
"""
from __future__ import annotations

import numpy as np


def clip_box(box, hw):
    h, w = hw
    x1, y1, x2, y2 = box
    x1, x2 = np.clip([x1, x2], 0, w - 1)
    y1, y2 = np.clip([y1, y2], 0, h - 1)
    return float(x1), float(y1), float(x2), float(y2)


def central_region(box, frac: float, hw) -> tuple[int, int, int, int]:
    """Integer slice bounds (y0, y1, x0, x1) of the central `frac` (per side) of the box."""
    x1, y1, x2, y2 = clip_box(box, hw)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    hw_, hh = 0.5 * frac * (x2 - x1), 0.5 * frac * (y2 - y1)
    x0, x1_ = int(np.floor(cx - hw_)), int(np.ceil(cx + hw_))
    y0, y1_ = int(np.floor(cy - hh)), int(np.ceil(cy + hh))
    x1_ = max(x1_, x0 + 1)
    y1_ = max(y1_, y0 + 1)
    return y0, y1_, x0, x1_


def center_depth(depth: np.ndarray, box) -> float:
    x1, y1, x2, y2 = clip_box(box, depth.shape)
    return float(depth[int(round(0.5 * (y1 + y2))), int(round(0.5 * (x1 + x2)))])


def median_depth(depth: np.ndarray, box, frac: float) -> float:
    y0, y1, x0, x1 = central_region(box, frac, depth.shape)
    return float(np.median(depth[y0:y1, x0:x1]))


def percentile_depth(depth: np.ndarray, box, frac: float, q: float) -> float:
    """q-th percentile of depth in the central region (q < 50 leans toward the nearest surface)."""
    y0, y1, x0, x1 = central_region(box, frac, depth.shape)
    return float(np.percentile(depth[y0:y1, x0:x1], q))


def reference_depth(gt: np.ndarray, box, frac: float, min_valid: int) -> tuple[float, int]:
    """Median of valid GT in the central region. Returns (nan, n) if too few valid pixels."""
    y0, y1, x0, x1 = central_region(box, frac, gt.shape)
    patch = gt[y0:y1, x0:x1]
    vals = patch[patch > 0]
    if vals.size < min_valid:
        return float("nan"), int(vals.size)
    return float(np.median(vals)), int(vals.size)


def vehicle_distances(depth: np.ndarray, box, frac: float) -> dict:
    return {"center": center_depth(depth, box), "median": median_depth(depth, box, frac)}


def proximity_label(d: float, intervals: list[float]) -> int:
    """Index of the proximity interval: intervals=[10, 20] -> 0: <10m, 1: 10-20m, 2: >=20m."""
    for i, t in enumerate(intervals):
        if d < t:
            return i
    return len(intervals)
