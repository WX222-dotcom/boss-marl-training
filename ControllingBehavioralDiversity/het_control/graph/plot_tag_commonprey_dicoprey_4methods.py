"""simple_tag/IPPO, COMMON FROZEN DiCo-seed-0 PREY (hash 47f30f634436dee8), 7_980_000 frames:
BOSS (switch 4.38M, BO-chosen) vs. FuPS vs. NoPS vs. DiCo (desired_snd=0.6), 10 paired seeds.
Metric: adversary reward_mean per iteration; mean +/- std over seeds; causal EMA(0.9) applied
per seed before averaging. BOSS pre-split segment (first 73 iterations) = same-seed FuPS run
(identical shared phase); phase 2 = `return_history` of the BOSS JSON.
    python plot_tag_commonprey_dicoprey_4methods.py -> tag_commonprey_dicoprey_4methods.{png,pdf}
"""
import glob, json, os, re
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
RS = HERE.parent / "run_scripts"
SEEDS = [405237538, 286039997, 549248104, 1714963974, 880086819, 828413900, 308068033, 955853190, 1289269038, 1277861466]
N, FPI, SWITCH = 133, 60_000, 4_380_000
STYLE = {  # color, lw, ls, label
    "BOSS": ("#2a78d6", 1.4, "-", "BOSS (switch 4.38M)"),
    "FuPS": ("#898781", 1.2, "--", "Full parameter sharing (FuPS)"),
    "NoPS": ("#eb6834", 1.2, "-.", "No parameter sharing (NoPS)"),
    "DiCo": ("#0b0b0b", 1.3, "-", "DiCo (desired_snd=0.6)"),
}
GRID = "#e1e0d9"


def ema(y, a=0.9):
    o = np.empty_like(y); o[0] = y[0]
    for i in range(1, len(y)): o[i] = a * o[i - 1] + (1 - a) * y[i]
    return o


res = {"FuPS": {}, "NoPS": {}, "DiCo": {}, "BOSS": {}}
# Map runs through the batch task logs (tasks started in the same second can share one hydra dir,
# so .hydra/config.yaml alone is ambiguous): each log has "self.log_dir: ..." and "=== ARM seed=S exit=0 ===".
for lg in sorted(glob.glob(str(RS / "tag_commonprey8M_dicoprey_7485660_*.log"))):
    txt = open(lg, errors="ignore").read()
    m = re.search(r"=== (\w+) seed=(\d+) exit=0 ===", txt); ld = re.search(r"self.log_dir: (\S+)", txt)
    if not (m and ld): print("SKIP (unfinished/no log_dir)", lg); continue
    arm, seed = m.group(1), int(m.group(2))
    f = Path(ld.group(1)) / "scalars/collection_adversary_reward_reward_mean.csv"
    y = np.loadtxt(f, delimiter=",").reshape(-1, 2)[:, -1]
    assert len(y) >= N, (lg, len(y))
    if seed in res[arm]: print("DUPLICATE", arm, seed, lg)
    res[arm][seed] = y[:N]
for s in SEEDS:
    f = RS / f"gradps_results/tag_commonprey_dicoprey_boss_seed{s}_20261117.json"
    if not f.exists() or s not in res["FuPS"]: continue
    r = json.load(open(f)); r = r[0] if isinstance(r, list) else r
    assert r["switch_frame"] == SWITCH
    res["BOSS"][s] = np.concatenate([res["FuPS"][s][:SWITCH // FPI], np.array(r["return_history"])])[:N]

fig, ax = plt.subplots(figsize=(7.4, 4.3), dpi=200)
ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
x = (np.arange(N) + 1) * FPI / 1e6
summary = {}
for arm in ["FuPS", "DiCo", "NoPS", "BOSS"]:
    col, lw, ls, lab = STYLE[arm]
    Y = np.array([ema(v) for v in res[arm].values()])
    mu, sd = Y.mean(0), Y.std(0)
    ax.fill_between(x, mu - sd, mu + sd, color=col, alpha=0.12, linewidth=0, zorder=2)
    ax.plot(x, mu, color=col, lw=lw, ls=ls, label=f"{lab}, n={len(Y)}", zorder=3)
    fin = np.array([v[-5:].mean() for v in res[arm].values()]); summary[arm] = (fin.mean(), fin.std(ddof=1), len(fin))
    ax.annotate(f"{fin.mean():.2f}", (x[-1], mu[-1]), xytext=(4, {"BOSS": 5, "NoPS": -5, "FuPS": -5, "DiCo": 5}[arm]), textcoords="offset points", va="center", fontsize=8, color="#444")
ax.axvline(SWITCH / 1e6, color="#2a78d6", lw=0.6, ls=":", zorder=1)
ax.set_xlim(0, 8.4); ax.set_xlabel("Frames (M)"); ax.set_ylabel("Predator (adversary) reward per step")
ax.set_title("Predator-prey/IPPO, common frozen DiCo prey: four methods", fontsize=10)
for s in ("top", "right"): ax.spines[s].set_visible(False)
for s in ("left", "bottom"): ax.spines[s].set_color("#898781")
ax.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor=GRID, fontsize=8)
fig.tight_layout()
for e in ("png", "pdf"): fig.savefig(HERE / f"tag_commonprey_dicoprey_4methods.{e}")
for k, (m, s, n) in summary.items(): print(f"{k}: {m:.3f} ± {s:.3f} (n={n})")
