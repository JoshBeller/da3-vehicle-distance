"""Depth metrics, evaluated only at valid GT locations."""
from __future__ import annotations

import numpy as np


def valid_mask(gt: np.ndarray, max_depth: float, min_depth: float = 1e-3) -> np.ndarray:
    return (gt > min_depth) & (gt <= max_depth)


def pixel_errors(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> dict:
    p, g = pred[mask].astype(np.float64), gt[mask].astype(np.float64)
    if g.size == 0:
        return {"n": 0}
    p = np.maximum(p, 1e-3)
    ratio = np.maximum(p / g, g / p)
    return {
        "n": int(g.size),
        "mae": float(np.mean(np.abs(p - g))),
        "abs_rel": float(np.mean(np.abs(p - g) / g)),
        "rmse": float(np.sqrt(np.mean((p - g) ** 2))),
        "delta1": float(np.mean(ratio < 1.25)),
    }


def binned_pixel_sums(pred, gt, mask, bins) -> dict:
    """Per distance bin sums so results can be aggregated across images exactly."""
    out = {}
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = mask & (gt >= lo) & (gt < hi)
        p, g = np.maximum(pred[m].astype(np.float64), 1e-3), gt[m].astype(np.float64)
        out[f"{lo:g}-{hi:g}"] = {"n": int(g.size), "sum_ae": float(np.abs(p - g).sum()),
                                  "sum_rel": float((np.abs(p - g) / np.maximum(g, 1e-6)).sum())}
    return out


def iou(a, b) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match_boxes(gt_boxes, pred_boxes, thr: float) -> list[int | None]:
    """Greedy IoU matching (highest IoU first). Returns, per GT box, the matched pred index or None."""
    pairs = sorted(((iou(g, p), i, j) for i, g in enumerate(gt_boxes) for j, p in enumerate(pred_boxes)), reverse=True)
    out: list[int | None] = [None] * len(gt_boxes)
    used = set()
    for v, i, j in pairs:
        if v < thr:
            break
        if out[i] is None and j not in used:
            out[i] = j
            used.add(j)
    return out


def distance_bin(d: float, bins) -> str | None:
    for lo, hi in zip(bins[:-1], bins[1:]):
        if lo <= d < hi:
            return f"{lo:g}-{hi:g}"
    return None
