"""Interactive tool for the 50-100 ground-truth vehicle boxes.

Shows each eval frame with LiDAR GT points overlaid (so you can see which vehicles
have enough valid depth). If outputs/pred/clean/<id>.json detections exist they
are shown as dashed suggestions.

Keys:
  drag mouse : draw a box          a : accept all suggestions (green ones only)
  u          : undo last box       n / space : save + next frame
  s          : skip frame          q : save + quit

Boxes whose central region has < min_valid_gt LiDAR points are drawn red and are
NOT saved (they cannot be evaluated). Output: annotations/vehicles.json

    python scripts/annotate_boxes.py --target 80
"""
import argparse
import json
import os

import cv2
import numpy as np

from _common import annotations_path, load_cfg, load_split, out_path
from src.data_kitti import load_gt_depth, load_rgb
from src.distance import reference_depth

ap = argparse.ArgumentParser()
ap.add_argument("--config")
ap.add_argument("--target", type=int, default=80, help="stop after this many accepted boxes")
args = ap.parse_args()
cfg = load_cfg(args.config)
dc = cfg["distance"]

ann_path = annotations_path()
os.makedirs(os.path.dirname(ann_path), exist_ok=True)
ann = json.load(open(ann_path)) if os.path.exists(ann_path) else {}

state = {"boxes": [], "drag": None, "cur": None}


def on_mouse(ev, x, y, flags, _):
    if ev == cv2.EVENT_LBUTTONDOWN:
        state["drag"] = (x, y)
    elif ev == cv2.EVENT_MOUSEMOVE and state["drag"]:
        state["cur"] = (x, y)
    elif ev == cv2.EVENT_LBUTTONUP and state["drag"]:
        x0, y0 = state["drag"]
        if abs(x - x0) > 5 and abs(y - y0) > 5:
            state["boxes"].append([min(x0, x), min(y0, y), max(x0, x), max(y0, y)])
        state["drag"] = state["cur"] = None


def ok(gt, box):
    return not np.isnan(reference_depth(gt, box, dc["region_frac"], dc["min_valid_gt"])[0])


cv2.namedWindow("annotate")
cv2.setMouseCallback("annotate", on_mouse)
total = sum(len(v) for v in ann.values())
for s in load_split(cfg)["eval"]:
    if s.sample_id in ann or total >= args.target:
        continue
    rgb, gt = load_rgb(s.image_path), load_gt_depth(s.gt_path)
    base = rgb[..., ::-1].copy()
    ys, xs = np.nonzero(gt)
    base[ys, xs] = (0.5 * base[ys, xs] + [0, 127, 127]).astype(np.uint8)  # yellow-ish LiDAR dots
    sugg = []
    det_p = out_path(cfg, "pred", "clean", s.sample_id + ".json")
    if os.path.exists(det_p):
        sugg = [d["box"] for d in json.load(open(det_p))["dets"]]
    state["boxes"] = []
    action = None
    while action is None:
        img = base.copy()
        for b in sugg:
            cv2.rectangle(img, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (200, 200, 200), 1)
        for b in state["boxes"]:
            cv2.rectangle(img, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (0, 220, 0) if ok(gt, b) else (0, 0, 255), 2)
        if state["drag"] and state["cur"]:
            cv2.rectangle(img, state["drag"], state["cur"], (255, 255, 0), 1)
        cv2.putText(img, f"{s.sample_id}  accepted total: {total}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow("annotate", img)
        k = cv2.waitKey(20) & 0xFF
        if k == ord("a"):
            state["boxes"] += [b for b in sugg if ok(gt, b)]
        elif k == ord("u") and state["boxes"]:
            state["boxes"].pop()
        elif k in (ord("n"), ord(" "), ord("s"), ord("q")):
            action = chr(k)
    if action != "s":
        good = [b for b in state["boxes"] if ok(gt, b)]
        ann[s.sample_id] = good
        total += len(good)
        json.dump(ann, open(ann_path, "w"), indent=1)
    if action == "q":
        break
cv2.destroyAllWindows()
print(f"saved {total} boxes over {len(ann)} frames -> {ann_path}")
