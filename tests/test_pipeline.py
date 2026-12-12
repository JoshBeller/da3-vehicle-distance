"""Unit tests + a synthetic end-to-end run (no GPU, no KITTI, no DA3 needed).

    pytest -q tests
"""
import json
import os
import subprocess
import sys

import cv2
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import degrade  # noqa: E402
from src.depth_model import canonical_to_metric  # noqa: E402
from src.distance import center_depth, median_depth, proximity_label, reference_depth  # noqa: E402
from src.metrics import iou, match_boxes, pixel_errors  # noqa: E402


def test_canonical_to_metric_accounts_for_resize():
    K = np.array([[720.0, 0, 600], [0, 720.0, 180], [0, 0, 1]])
    net = np.full((126, 504), 10.0, np.float32)  # processed at 504 wide from 1200 wide
    out = canonical_to_metric(net, K, (300, 1200))
    assert out.shape == (300, 1200)
    expected = 720 * (504 / 1200) * 10 / 300  # = 10.08
    assert np.allclose(out, expected, rtol=1e-4)


def test_center_vs_median_background_bleed():
    depth = np.full((100, 100), 50.0, np.float32)  # background 50 m
    depth[20:80, 20:80] = 12.0                      # car at 12 m
    depth[50, 50] = 50.0                            # one bad pixel exactly at center (e.g. window)
    box = [20, 20, 80, 80]
    assert center_depth(depth, box) == 50.0
    assert median_depth(depth, box, 0.5) == 12.0


def test_reference_needs_valid_points():
    gt = np.zeros((100, 100), np.float32)
    gt[45:55:2, 45:55:2] = 15.0  # 25 sparse points
    assert reference_depth(gt, [20, 20, 80, 80], 0.5, 20)[0] == 15.0
    assert np.isnan(reference_depth(gt, [20, 20, 80, 80], 0.5, 30)[0])


def test_metrics_and_matching():
    g = np.array([[10.0, 20.0]]); p = np.array([[11.0, 18.0]]); m = g > 0
    e = pixel_errors(p, g, m)
    assert np.isclose(e["mae"], 1.5) and np.isclose(e["abs_rel"], (0.1 + 0.1) / 2)
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert match_boxes([[0, 0, 10, 10], [50, 50, 60, 60]], [[1, 1, 10, 10]], 0.5) == [0, None]
    assert [proximity_label(d, [10, 20]) for d in (5, 15, 25)] == [0, 1, 2]


def test_degradations_keep_shape():
    img = (np.random.default_rng(0).random((40, 60, 3)) * 255).astype(np.uint8)
    assert degrade.reduce_brightness(img, 0.5).mean() < img.mean() * 0.55
    b = degrade.gaussian_blur(img, 2)
    assert b.shape == img.shape and b.std() < img.std()
    names = [c[0] for c in degrade.conditions({"brightness_factors": [1.0, 0.5], "blur_sigmas": [0, 2]})]
    assert names == ["clean", "bright_0.5", "blur_2"]


# ---------------------------------------------------------------- end to end
def _make_fake_kitti(root, rng):
    for sub in ("image", "groundtruth_depth", "intrinsics"):
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    H, W = 352, 1216
    K = np.array([[721.5, 0, 596.5], [0, 721.5, 149.8], [0, 0, 1]])
    cars = {}
    for drive in ("2011_09_26_drive_0002_sync", "2011_09_26_drive_0005_sync", "2011_09_28_drive_0037_sync"):
        for fr in range(8):
            frame = f"{fr * 5:010d}"
            depth = np.tile(np.linspace(80, 5, H)[:, None], (1, W)).astype(np.float32)  # road gets closer at bottom
            boxes = []
            for _ in range(3):
                d = rng.uniform(6, 45)
                w = int(1800 / d); h = int(w * 0.7)
                x1 = int(rng.uniform(0, W - w)); y1 = int(min(H - h - 1, 150 + 900 / d))
                depth[y1:y1 + h, x1:x1 + w] = d
                boxes.append([x1, y1, x1 + w, y1 + h])
            lidar = rng.random((H, W)) < 0.06
            lidar[: H // 3] = False
            gt = np.where(lidar, depth, 0)
            img = (np.clip(255 - depth * 3, 0, 255)[..., None] * [1, 0.9, 0.8]).astype(np.uint8)
            name = f"{drive}_image_{frame}_image_02"
            cv2.imwrite(os.path.join(root, "image", name + ".png"), img)
            cv2.imwrite(os.path.join(root, "groundtruth_depth", f"{drive}_groundtruth_depth_{frame}_image_02.png"),
                        (gt * 256).astype(np.uint16))
            np.savetxt(os.path.join(root, "intrinsics", name + ".txt"), K.reshape(1, 9))
            cars[f"{drive}_{frame}_image_02"] = (depth, boxes)
    return cars


def test_end_to_end_synthetic(tmp_path):
    rng = np.random.default_rng(0)
    kitti = tmp_path / "kitti"
    cars = _make_fake_kitti(str(kitti), rng)
    out = tmp_path / "outputs"
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "default.yaml")))
    cfg["data"]["kitti_root"] = str(kitti)
    cfg["data"]["dev_frac"] = 0.3
    cfg["out_dir"] = str(out)
    cfg_path = tmp_path / "cfg.yaml"
    yaml.safe_dump(cfg, open(cfg_path, "w"))
    ann_path = str(tmp_path / "vehicles.json")
    env = {k: v for k, v in os.environ.items() if k not in ("KITTI_ROOT", "OUT_DIR")}
    env["ANN_PATH"] = ann_path

    def run(*a):
        r = subprocess.run([sys.executable, *a, "--config", str(cfg_path)], cwd=ROOT, capture_output=True, text=True,
                           env=env)
        assert r.returncode == 0, f"{a[0]} failed:\n{r.stderr[-3000:]}"
        return r

    run("scripts/make_split.py")
    split = json.load(open(out / "split.json"))
    assert {d["drive"] for d in split["dev"]}.isdisjoint({d["drive"] for d in split["eval"]})

    # fake "model outputs": noisy depth whose error grows with degradation; detector misses some cars
    ann = {}
    for name, kind, level in degrade.conditions(cfg["degradation"]):
        sev = 0 if kind == "none" else (1 - level if kind == "brightness" else level / 4)
        os.makedirs(out / "pred" / name, exist_ok=True)
        for d in split["dev"] + split["eval"]:
            depth, boxes = cars[d["sample_id"]]
            noisy = depth * (1 + rng.normal(0, 0.05 + 0.1 * sev, depth.shape))
            for b in boxes:  # center pixel hits background sometimes -> center method should be worse
                cx, cy = (b[0] + b[2]) // 2, (b[1] + b[3]) // 2
                if rng.random() < 0.4:
                    noisy[cy - 1:cy + 2, cx - 1:cx + 2] = 60
            np.save(out / "pred" / name / f"{d['sample_id']}.npy", noisy.astype(np.float16))
            dets = [{"box": [b[0] + 2, b[1] + 1, b[2] - 1, b[3] + 2], "cls": "car", "score": 0.9}
                    for b in boxes if rng.random() > 0.2 + 0.4 * sev]
            json.dump({"dets": dets, "stats": {"runtime_s": 0.1, "det_runtime_s": 0.02, "peak_mem_mb": 3000}},
                      open(out / "pred" / name / f"{d['sample_id']}.json", "w"))
            if name == "clean" and d in split["eval"]:
                ann[d["sample_id"]] = boxes
    json.dump(ann, open(ann_path, "w"))
    r = run("scripts/evaluate.py")
    print(r.stdout)
    run("scripts/make_plots.py")
    run("scripts/failure_cases.py", "--k", "4")
    run("scripts/failure_cases.py", "--k", "3", "--source", "pred")
    cal = run("scripts/calibrate.py").stdout
    assert "scale fitted on dev" in cal and (out / "results" / "calibration.csv").exists()
    exp = run("scripts/experiments.py", "--fake", "--res", "504,1008").stdout
    print(exp)
    assert "Best" in exp and (out / "results" / "experiments_final.txt").exists()
    import pandas as pd
    ed = pd.read_csv(out / "results" / "experiments_dev.csv")
    assert len(ed) == 4 * 5 * 3  # 2 res x 2 flip settings x 5 readers x 3 calibrations

    import pandas as pd
    s = pd.read_csv(out / "results" / "vehicle_summary.csv")
    clean = s[(s.source == "gt_boxes") & (s.condition == "clean") & (s.bin == "all")].set_index("method")
    assert clean.loc["median", "mae"] < clean.loc["center", "mae"]  # aggregation helps on this synthetic data
    blur = s[(s.source == "gt_boxes") & (s.condition == "blur_4") & (s.bin == "all")].set_index("method")
    assert blur.loc["median", "abs_rel"] > clean.loc["median", "abs_rel"]
    cov = pd.read_csv(out / "results" / "coverage.csv")
    assert 0 < cov[(cov.condition == "clean") & (cov.bin == "all")].coverage.iloc[0] <= 1
    for f in ["center_vs_median_gt_boxes.png", "robustness_blur.png", "robustness_brightness.png",
              "coverage.png", "pred_vs_ref_scatter.png", "failures_gt_center_clean.png",
              "failures_pred_center_clean.png"]:
        assert (out / "figures" / f).exists(), f
