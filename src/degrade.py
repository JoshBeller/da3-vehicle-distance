"""Controlled image degradations. Geometry is untouched, so the same GT applies."""
from __future__ import annotations

import cv2
import numpy as np


def reduce_brightness(rgb: np.ndarray, factor: float) -> np.ndarray:
    """Scale intensities by factor in (0, 1]. factor=1 -> unchanged."""
    if factor >= 1.0:
        return rgb.copy()
    return np.clip(rgb.astype(np.float32) * factor, 0, 255).round().astype(np.uint8)


def gaussian_blur(rgb: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return rgb.copy()
    k = int(2 * np.ceil(3 * sigma) + 1)  # cover +-3 sigma
    return cv2.GaussianBlur(rgb, (k, k), sigmaX=sigma, sigmaY=sigma)


def conditions(cfg: dict) -> list[tuple[str, str, float]]:
    """List of (condition_name, kind, level). 'clean' is always first."""
    out = [("clean", "none", 0.0)]
    for f in cfg["brightness_factors"]:
        if f < 1.0:
            out.append((f"bright_{f:g}", "brightness", float(f)))
    for s in cfg["blur_sigmas"]:
        if s > 0:
            out.append((f"blur_{s:g}", "blur", float(s)))
    return out


def apply(rgb: np.ndarray, kind: str, level: float) -> np.ndarray:
    if kind == "none":
        return rgb.copy()
    if kind == "brightness":
        return reduce_brightness(rgb, level)
    if kind == "blur":
        return gaussian_blur(rgb, level)
    raise ValueError(kind)
