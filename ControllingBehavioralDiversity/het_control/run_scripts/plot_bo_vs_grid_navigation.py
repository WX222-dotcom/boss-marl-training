"""Two-panel BO vs grid vs random figure for navigation (5 seeds, 8 evals each).

Left : paired dot plot, average final_return over the 8 evaluated points, per seed, three methods.
Right: every evaluated point (switch frame vs return), all seeds pooled.
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "gradps_results")
OUT = os.path.join(HERE, "..", "graph", "navigation_bo_vs_grid.png")
SEEDS = [0, 18129145, 1054189133, 2041512140, 907734981]


def load_bo(seed):
    f = (os.path.join(R, "navigation_bo_results_20260915.json") if seed == 0
         else os.path.join(R, f"navigation_bo_seed{seed}_20261112.json"))
    return [(e["switch_frame"], e["final_return"]) for e in json.load(open(f))]


def load_grid(seed):
    d = os.path.join(R, "navigation_grid_20261112" if seed == 0
                     else f"navigation_grid_seed{seed}_20261112")
    pts = []
    for f in glob.glob(os.path.join(d, "*.json")):
        e = json.load(open(f))
        if e.get("in_linear", True):
            pts.append((e["switch_frame"], e["final_return"]))
    return sorted(pts)


def load_random(s):
    d = os.path.join(R, f"navigation_random_seed{s}_20261114")
    return sorted((e["switch_frame"], e["final_return"])
                  for e in (json.load(open(f)) for f in glob.glob(os.path.join(d, "*.json"))))


rnd = {s: load_random(s) for s in SEEDS}
bo = {s: load_bo(s) for s in SEEDS}
grid = {s: load_grid(s) for s in SEEDS}
for s in SEEDS:
    assert len(bo[s]) == 8 and len(grid[s]) == 8 and len(rnd[s]) == 8, (s, len(bo[s]), len(grid[s]), len(rnd[s]))

avg_bo = np.array([np.mean([r for _, r in bo[s]]) for s in SEEDS])
avg_gr = np.array([np.mean([r for _, r in grid[s]]) for s in SEEDS])
avg_rn = np.array([np.mean([r for _, r in rnd[s]]) for s in SEEDS])
diff = avg_bo - avg_gr
diff_r = avg_bo - avg_rn
print("avg grid", avg_gr.round(4), "avg BO", avg_bo.round(4))
print(f"BO - random {diff_r.mean():+.4f}; BO higher {int((diff_r > 0).sum())}/{len(diff_r)}")
print(f"paired diff {diff.mean():+.4f} +- {diff.std(ddof=1) / np.sqrt(len(diff)):.4f} (SEM); "
      f"BO higher {int((diff > 0).sum())}/{len(diff)}")

C_BO, C_GR, C_RN, GREY = "#2a6fdb", "#e0732b", "#8a4fbf", "#9aa0a6"
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1.1, 1.6]})

# left: paired dots (grid, random, BO)
for g, r, o in zip(avg_gr, avg_rn, avg_bo):
    a.plot([0, 1, 2], [g, r, o], color=GREY, lw=1.2, zorder=1)
a.scatter(np.zeros(5), avg_gr, color=C_GR, s=36, zorder=2)
a.scatter(np.ones(5), avg_rn, color=C_RN, s=36, zorder=2)
a.scatter(np.full(5, 2), avg_bo, color=C_BO, s=36, zorder=2)
a.plot([0, 1, 2], [avg_gr.mean(), avg_rn.mean(), avg_bo.mean()], color="k", lw=2.5, marker="D", ms=8, zorder=3)
a.set_xticks([0, 1, 2], ["Grid\n(linear, 8 pts)", "Random\n(uniform, 8 pts)", "BO\n(8 evals)"])
a.set_xlim(-0.4, 2.4)
a.set_ylabel("Mean return over the 8 evaluated points")
a.set_title(f"Per seed, paired (n=5)\nBO higher than grid {int((diff > 0).sum())}/5, "
            f"than random {int((diff_r > 0).sum())}/5", fontsize=10)

# right: evaluated points, high-reward region defined by return (>= 95% of the best value seen anywhere)
allpts = [pt for d in (bo, grid, rnd) for s in SEEDS for pt in d[s]]
THR = 0.95 * max(r for _, r in allpts)
hi = {n: sum(r >= THR for s in SEEDS for _, r in d[s]) for n, d in (("Grid", grid), ("Random", rnd), ("BO", bo))}
hi_x = max(x for x, r in allpts if r >= THR)
print("high-reward threshold", round(THR, 4), "counts /40:", hi, "max switch in region", hi_x)
b.axhspan(THR, 0.0325, color="#dcebdc", zorder=0)
b.axhline(THR, color="#6b9b6b", lw=1, ls="--", zorder=0)
for s in SEEDS:
    b.scatter(*zip(*grid[s]), marker="s", s=34, facecolors="none", edgecolors=C_GR, alpha=0.7)
    b.scatter(*zip(*rnd[s]), marker="^", s=30, color=C_RN, alpha=0.6)
    b.scatter(*zip(*bo[s]), marker="o", s=26, color=C_BO, alpha=0.6)
b.set_ylim(0.0055, 0.0325)
b.set_xscale("log")
b.set_xlabel("Switch point (frames, log scale)")
b.set_ylabel("Final return (last-5-iter mean)")
b.set_title(f"Every evaluated point, 5 seeds pooled\nshaded = high-reward region (return \u2265 {THR:.4f}, 95% of max)", fontsize=10)
from matplotlib.lines import Line2D
b.legend(handles=[
    Line2D([], [], marker="s", ls="", mfc="none", mec=C_GR, label=f"Grid: {hi['Grid']}/40 in region"),
    Line2D([], [], marker="^", ls="", color=C_RN, label=f"Random: {hi['Random']}/40 in region"),
    Line2D([], [], marker="o", ls="", color=C_BO, label=f"BO: {hi['BO']}/40 in region")],
    frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 0.80))

for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=200)
print("saved", os.path.normpath(OUT))
