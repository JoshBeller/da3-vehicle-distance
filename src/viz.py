"""Drawing helpers for the demo video and failure-case figures."""
from __future__ import annotations

import cv2
import numpy as np

from .distance import proximity_label

# RGB colors per proximity interval (near -> far)
PROX_COLORS = [(230, 40, 40), (245, 190, 30), (40, 200, 80), (80, 160, 255)]


def colorize_depth(depth: np.ndarray, max_depth: float = 80.0) -> np.ndarray:
    """Log-depth colormap (near = bright), RGB uint8."""
    dmin = 2.0
    norm = 1.0 - np.log(np.clip(depth, dmin, max_depth) / dmin) / np.log(max_depth / dmin)
    bgr = cv2.applyColorMap((np.clip(norm, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
    return bgr[..., ::-1].copy()


def draw_vehicles(rgb: np.ndarray, dets: list[dict], intervals: list[float]) -> np.ndarray:
    """dets: dicts with 'box' and 'dist' (meters). Box color = proximity interval."""
    out = rgb.copy()
    for d in dets:
        x1, y1, x2, y2 = map(int, d["box"])
        k = proximity_label(d["dist"], intervals)
        c = PROX_COLORS[min(k, len(PROX_COLORS) - 1)]
        thick = 3 if k == 0 else 2
        cv2.rectangle(out, (x1, y1), (x2, y2), c, thick)
        label = f"{d['dist']:.1f} m"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), c, -1)
        cv2.putText(out, label, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
    return out


def legend(width: int, intervals: list[float]) -> np.ndarray:
    bar = np.full((28, width, 3), 20, np.uint8)
    edges = [0] + list(intervals)
    labels = [f"< {intervals[0]:g} m"] + [f"{a:g}-{b:g} m" for a, b in zip(edges[1:-1], edges[2:])] + [f">= {intervals[-1]:g} m"]
    x = 8
    for i, t in enumerate(labels):
        c = PROX_COLORS[min(i, len(PROX_COLORS) - 1)]
        cv2.rectangle(bar, (x, 7), (x + 14, 21), c, -1)
        cv2.putText(bar, t, (x + 20, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
        x += 30 + 9 * len(t)
    return bar
