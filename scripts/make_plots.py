"""Report figures from outputs/results/*.csv -> outputs/figures/*.png

    python scripts/make_plots.py
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from _common import load_cfg, out_path  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config")
args = ap.parse_args()
cfg = load_cfg(args.config)
res = lambda n: out_path(cfg, "results", n)  # noqa: E731
fig_p = lambda n: out_path(cfg, "figures", n)  # noqa: E731

bin_order = [f"{a:g}-{b:g}" for a, b in zip(cfg["distance"]["bins"][:-1], cfg["distance"]["bins"][1:])]
COL = {"center": "#4C72B0", "median": "#DD8452"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

def read(name):
    """Empty CSVs (e.g. no annotated boxes yet) become empty DataFrames instead of crashing."""
    try:
        return pd.read_csv(res(name))
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return pd.DataFrame()


summ = read("vehicle_summary.csv")
pix = read("pixel_metrics.csv")

# 1) center vs median, by distance bin (clean)
for source, title in [("gt_boxes", "annotated boxes"), ("pred_boxes", "detected boxes")]:
    d = summ[(summ.source == source) & (summ.condition == "clean") & (summ.bin.isin(bin_order))]
    if d.empty:
        continue
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, metric, lab in [(axes[0], "mae", "MAE (m)"), (axes[1], "abs_rel", "AbsRel")]:
        w = 0.38
        for k, m in enumerate(["center", "median"]):
            dm = d[d.method == m].set_index("bin").reindex(bin_order)
            xs = [i + (k - 0.5) * w for i in range(len(bin_order))]
            ax.bar(xs, dm[metric], w, label=m, color=COL[m])
        ax.set_xticks(range(len(bin_order)), [f"{b} m" for b in bin_order])
        ax.set_ylabel(lab)
        ax.set_xlabel("reference distance")
    n = d[d.method == "center"].set_index("bin").reindex(bin_order)["n"].fillna(0).astype(int).tolist()
    axes[0].legend(frameon=False)
    fig.suptitle(f"Vehicle distance error: center vs median ({title}); n per bin = {n}")
    fig.tight_layout()
    fig.savefig(fig_p(f"center_vs_median_{source}.png"), dpi=200)
    plt.close(fig)

# 2) robustness: error vs degradation severity
for kind, xlabel, flip in [("brightness", "brightness factor", True), ("blur", "Gaussian blur sigma (px)", False)]:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    # pixel-level
    p = pix[(pix.bin == f"0-{cfg['depth']['max_depth']:g}") & ((pix.kind == kind) | (pix.kind == "none"))].copy()
    p["x"] = p.apply(lambda r: (1.0 if kind == "brightness" else 0.0) if r.kind == "none" else r.level, axis=1)
    p = p.sort_values("x")
    axes[0].plot(p.x, p.abs_rel, "o-", color="k")
    axes[0].set_title("dense depth (all valid px)")
    axes[0].set_ylabel("AbsRel")
    # vehicle-level
    s = pd.DataFrame() if summ.empty else summ[(summ.source == "gt_boxes") & (summ.bin == "all") & ((summ.kind == kind) | (summ.kind == "none"))].copy()
    if not s.empty:
        s["x"] = s.apply(lambda r: (1.0 if kind == "brightness" else 0.0) if r.kind == "none" else r.level, axis=1)
        for m in ["center", "median"]:
            sm = s[s.method == m].sort_values("x")
            axes[1].plot(sm.x, sm.mae, "o-", label=m, color=COL[m])
        axes[1].legend(frameon=False)
    axes[1].set_title("vehicle distance (annotated boxes)")
    axes[1].set_ylabel("MAE (m)")
    for ax in axes:
        ax.set_xlabel(xlabel)
        if flip:
            ax.invert_xaxis()  # left = clean, right = darker
    fig.tight_layout()
    fig.savefig(fig_p(f"robustness_{kind}.png"), dpi=200)
    plt.close(fig)

# 3) coverage vs degradation
cov = read("coverage.csv")
if not cov.empty:
    c = cov[cov.bin == "all"].copy()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(c.condition, c.coverage, color="#55A868")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("detection coverage")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(fig_p("coverage.png"), dpi=200)
    plt.close(fig)

# 4) scatter: predicted vs reference
g = read("vehicles_gt.csv")
if g.empty:  # no annotations yet: scatter the detected boxes instead
    g = read("vehicles_pred.csv")
g = g[g.condition == "clean"] if not g.empty else g
if not g.empty:
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    for m in ["center", "median"]:
        ax.scatter(g.ref, g[f"pred_{m}"], s=14, alpha=0.7, label=m, color=COL[m])
    lim = max(g.ref.max(), g[["pred_center", "pred_median"]].max().max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("reference distance (m)"); ax.set_ylabel("predicted distance (m)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_p("pred_vs_ref_scatter.png"), dpi=200)
    plt.close(fig)
print("figures written to", out_path(cfg, "figures", ""))
