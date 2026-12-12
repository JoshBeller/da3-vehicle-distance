"""Annotated driving video: detections + distance labels + proximity colors | depth map.

Use a KITTI *raw* drive (image_02/data/*.png) and its calib_cam_to_cam.txt:

    python scripts/demo_video.py \
        --frames data/kitti_raw/2011_09_26/2011_09_26_drive_0009_sync/image_02/data \
        --calib  data/kitti_raw/2011_09_26/calib_cam_to_cam.txt \
        --out outputs/demo_0009.mp4 --method median --fps 10

Any folder of frames works; pass --fx/--fy/--cx/--cy instead of --calib.
"""
import argparse
import os
from glob import glob

import cv2
import numpy as np
from tqdm import tqdm

from _common import load_cfg
from src.data_kitti import load_rgb
from src.depth_model import DA3Metric
from src.detector import VehicleDetector
from src.distance import vehicle_distances
from src.viz import colorize_depth, draw_vehicles, legend


def read_kitti_calib(path, cam="02"):
    for line in open(path):
        if line.startswith(f"P_rect_{cam}:"):
            P = np.array(line.split()[1:], dtype=np.float64).reshape(3, 4)
            return P[:, :3]
    raise ValueError(f"P_rect_{cam} not in {path}")


ap = argparse.ArgumentParser()
ap.add_argument("--config")
ap.add_argument("--frames", required=True)
ap.add_argument("--calib")
ap.add_argument("--fx", type=float); ap.add_argument("--fy", type=float)
ap.add_argument("--cx", type=float); ap.add_argument("--cy", type=float)
ap.add_argument("--out", default="outputs/demo.mp4")
ap.add_argument("--method", default="median", choices=["center", "median"])
ap.add_argument("--fps", type=float, default=10)
ap.add_argument("--max_frames", type=int, default=0)
args = ap.parse_args()
cfg = load_cfg(args.config)

K = read_kitti_calib(args.calib) if args.calib else np.array([[args.fx, 0, args.cx], [0, args.fy, args.cy], [0, 0, 1]])
paths = sorted(glob(os.path.join(args.frames, "*.png")) + glob(os.path.join(args.frames, "*.jpg")))
if args.max_frames:
    paths = paths[: args.max_frames]
assert paths, f"no frames in {args.frames}"

dm = DA3Metric(cfg["depth"]["model_id"], cfg["device"], cfg["depth"]["process_res"])
det = VehicleDetector(cfg["detector"]["weights"], cfg["detector"]["conf"], cfg["device"])
intervals = cfg["distance"]["proximity_intervals"]

writer = None
for p in tqdm(paths):
    rgb = load_rgb(p)
    depth, _ = dm.predict(rgb, K)
    dets, _ = det.detect(rgb)
    for d in dets:
        d["dist"] = vehicle_distances(depth, d["box"], cfg["distance"]["region_frac"])[args.method]
    left = draw_vehicles(rgb, dets, intervals)
    right = colorize_depth(depth, cfg["depth"]["max_depth"])
    frame = np.vstack([left, right, legend(rgb.shape[1], intervals)])  # stacked: KITTI frames are wide
    if writer is None:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (frame.shape[1], frame.shape[0]))
    writer.write(frame[..., ::-1])
writer.release()
print("wrote", args.out, "- for slides/browser playback re-encode: ffmpeg -i in.mp4 -c:v libx264 -pix_fmt yuv420p out.mp4")
