"""Pretrained vehicle detector (Ultralytics YOLO, COCO weights, inference only)."""
from __future__ import annotations

import time

import numpy as np

# COCO ids: 2 car, 3 motorcycle, 5 bus, 7 truck
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


class VehicleDetector:
    def __init__(self, weights: str = "yolo11x.pt", conf: float = 0.35, device: str = "cuda"):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.conf = conf
        self.device = device

    def detect(self, rgb: np.ndarray) -> tuple[list[dict], float]:
        t0 = time.perf_counter()
        # ultralytics expects BGR numpy arrays
        res = self.model.predict(rgb[..., ::-1], conf=self.conf, classes=list(VEHICLE_CLASSES),
                                 device=self.device, verbose=False)[0]
        dt = time.perf_counter() - t0
        dets = []
        for (x1, y1, x2, y2), c, s in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy(),
                                          res.boxes.conf.cpu().numpy()):
            dets.append({"box": [float(x1), float(y1), float(x2), float(y2)],
                         "cls": VEHICLE_CLASSES.get(int(c), str(int(c))), "score": float(s)})
        return dets, dt
