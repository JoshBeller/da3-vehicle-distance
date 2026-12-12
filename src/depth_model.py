"""Depth Anything 3 metric-depth wrapper.

DA3Metric outputs depth in a *canonical* camera space (focal = 300 px at the
resolution the network actually processed). The official conversion is

    metric_depth_m = focal_px_at_processed_res * net_output / 300

KITTI intrinsics are given at the original image size, and DA3 resizes the
input internally (process_res), so we rescale fx/fy by the resize factor
before converting. The depth map is then resized back to the original image
size (depth values themselves are not changed by spatial resizing).

Install DA3 from https://github.com/ByteDance-Seed/Depth-Anything-3
(pip install -e . inside the repo). The API used below matches its README;
if the API changes, only this file needs editing.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

CANONICAL_FOCAL = 300.0


def canonical_to_metric(net_depth: np.ndarray, K: np.ndarray, orig_hw: tuple[int, int]) -> np.ndarray:
    """Convert DA3Metric canonical output (H_p, W_p) to metric depth at orig_hw (H, W)."""
    hp, wp = net_depth.shape
    h, w = orig_hw
    sx, sy = wp / w, hp / h
    focal_proc = 0.5 * (K[0, 0] * sx + K[1, 1] * sy)  # mean of fx, fy at processed resolution
    metric = focal_proc * net_depth.astype(np.float32) / CANONICAL_FOCAL
    if (hp, wp) != (h, w):
        metric = cv2.resize(metric, (w, h), interpolation=cv2.INTER_LINEAR)
    return metric


class DA3Metric:
    def __init__(self, model_id: str = "depth-anything/DA3METRIC-LARGE", device: str = "cuda", process_res: int = 504):
        import torch
        from depth_anything_3.api import DepthAnything3

        self.torch = torch
        self.device = device
        self.process_res = process_res
        self.model = DepthAnything3.from_pretrained(model_id).to(device).eval()

    def predict(self, rgb: np.ndarray, K: np.ndarray, process_res: int | None = None,
                flip_tta: bool = False) -> tuple[np.ndarray, dict]:
        """rgb: HxWx3 uint8 RGB. Returns (metric depth HxW float32, stats).
        flip_tta: also run the mirrored image and average (focal length is unchanged by a flip)."""
        if flip_tta:
            d1, st1 = self.predict(rgb, K, process_res, False)
            d2, st2 = self.predict(np.ascontiguousarray(rgb[:, ::-1]), K, process_res, False)
            st1["runtime_s"] += st2["runtime_s"]
            st1["peak_mem_mb"] = max(st1.get("peak_mem_mb", 0), st2.get("peak_mem_mb", 0))
            return 0.5 * (d1 + d2[:, ::-1]), st1
        torch = self.torch
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.inference_mode():
            pred = self.model.inference([rgb], process_res=process_res or self.process_res)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        net = np.asarray(pred.depth[0], dtype=np.float32)
        depth = canonical_to_metric(net, K, rgb.shape[:2])
        stats = {"runtime_s": dt, "proc_hw": list(net.shape)}
        if self.device.startswith("cuda"):
            stats["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2**20
        return depth, stats
