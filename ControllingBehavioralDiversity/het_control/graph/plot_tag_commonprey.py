"""simple_tag/IPPO with a COMMON FROZEN PREY (FixedPrey, NoPS seed-0 prey, hash 976cb97c68779699):
FuPS vs. NoPS vs. DiCo, seed 0, 12M frames. Reads the local csv scalars of the three runs.
Metric: adversary collection/adversary/reward/reward_mean (per-step). Style follows
plot_tag_freeze3M.py (project colors, causal EMA(0.9), faint raw curve).

    python plot_tag_commonprey.py  ->  tag_commonprey_12M.{png,pdf}
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "run_scripts" / "outputs" / "2026-11-16"
# launch-time folders of the 12M runs (tag_commonprey_12M_*_20261116.log)
DIRS = {"FuPS": "20-56-59", "NoPS": "20-57-23", "DiCo": "20-57-48"}
STYLE = {  # color, linewidth, linestyle, label  (same as plot_tag_freeze3M.py)
    "FuPS": ("#898781", 1.2, "--", "Full parameter sharing (FuPS)"),
    "NoPS": ("#eb6834", 1.2, "-.", "No parameter sharing (NoPS)"),
    "DiCo": ("#0b0b0b", 1.3, "-", "DiCo (desired_snd=0.6)"),
}
GRID = "#e1e0d9"
FRAMES_PER_ITER = 60_000
EMA_ALPHA = 0.9


def smooth(y, alpha=EMA_ALPHA):
    out = np.empty_like(y)
    out[0] = y[0]
    for i in range(1, len(y)):
        out[i] = alpha * out[i - 1] + (1 - alpha) * y[i]
    return out


def load(tag):
    d = next((RUNS / DIRS[tag]).glob("*/*/scalars"))
    return np.loadtxt(d / "collection_adversary_reward_reward_mean.csv", delimiter=",").reshape(-1, 2)[:, -1]


fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
for tag, (color, lw, ls, label) in STYLE.items():
    y = load(tag)
    x = (np.arange(len(y)) + 1) * FRAMES_PER_ITER / 1e6
    ax.plot(x, y, color=color, alpha=0.12, linewidth=0.8, zorder=2)
    ax.plot(x, smooth(y), color=color, linewidth=lw, linestyle=ls, label=label, zorder=3)
    ax.annotate(f"{y[-5:].mean():.2f}", (x[-1], smooth(y)[-1]), xytext=(4, 0),
                textcoords="offset points", va="center", fontsize=8, color="#444")
ax.set_xlim(0, 12.0)
ax.set_xlabel("Frames (M)")
ax.set_ylabel("Predator (adversary) reward per step")
ax.set_title("Predator-prey/IPPO, common frozen prey: FuPS vs. NoPS vs. DiCo (seed 0)", fontsize=10)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color("#898781")
ax.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor=GRID, fontsize=8)
fig.text(0.01, 0.005, "EMA(0.9) over per-iteration reward_mean, raw faint; number = mean of last 5 iterations. "
         "Prey: NoPS seed-0 checkpoint, frozen from frame 0.", fontsize=6.5, color="#666")
fig.tight_layout(rect=(0, 0.02, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(HERE / f"tag_commonprey_12M.{ext}")
print("saved", HERE / "tag_commonprey_12M.png")
