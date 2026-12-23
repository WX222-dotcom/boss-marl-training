"""simple_tag/IPPO, COMMON FROZEN NoPS-seed-0 PREY (hash 976cb97c68779699), 7_980_000 frames:
BOSS (switch 240K, BO-chosen) vs. FuPS vs. NoPS vs. DiCo (desired_snd=0.6), 10 paired seeds.
Metric: adversary reward_mean per iteration; mean +/- std over seeds; causal EMA(0.9) applied
per seed before averaging. BOSS pre-split segment (first 4 iterations) = same-seed FuPS run
(identical shared phase); phase 2 = `return_history` of the BOSS JSON.
    python plot_tag_commonprey_noprey_4methods.py -> tag_commonprey_noprey_4methods.{png,pdf}
"""
import glob, json, os, re
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
RS = HERE.parent / "run_scripts"
SEEDS = [405237538, 286039997, 549248104, 1714963974, 880086819, 828413900, 308068033, 955853190, 1289269038, 1277861466]
N, FPI, SWITCH = 133, 60_000, 240_000
STYLE = {  # color, lw, ls, label
    "BOSS": ("#2a78d6", 1.4, "-", "BOSS (switch 240K)"),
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
for cfg in glob.glob(str(RS / "outputs/2026-11-17/*/.hydra/config.yaml")):
    d = os.path.dirname(os.path.dirname(cfg))
    c = yaml.safe_load(open(cfg))
    ck = c.get("simple_tag_prey_ckpt") or ""
    if "a6ed581f" not in ck or c["experiment"]["max_n_frames"] != 7980000: continue
    f = glob.glob(d + "/*/*/scalars/collection_adversary_reward_reward_mean.csv")
    if not f: continue
    y = np.loadtxt(f[0], delimiter=",").reshape(-1, 2)[:, -1]
    if len(y) < N: continue
    m = str(c.get("model", {}))
    arm = "DiCo" if ("hetcontrol" in m or "desired_snd" in m) else ("FuPS" if c["experiment"]["share_policy_params"] else "NoPS")
    res[arm][c["seed"]] = y[:N]
for s in SEEDS:
    f = RS / f"gradps_results/tag_commonprey_boss_seed{s}_20261117.json"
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
ax.set_title("Predator-prey/IPPO, common frozen NoPS prey: four methods", fontsize=10)
for s in ("top", "right"): ax.spines[s].set_visible(False)
for s in ("left", "bottom"): ax.spines[s].set_color("#898781")
ax.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor=GRID, fontsize=8)
fig.tight_layout()
for e in ("png", "pdf"): fig.savefig(HERE / f"tag_commonprey_noprey_4methods.{e}")
for k, (m, s, n) in summary.items(): print(f"{k}: {m:.3f} ± {s:.3f} (n={n})")
