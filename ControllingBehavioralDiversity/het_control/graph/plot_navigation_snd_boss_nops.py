"""Navigation SND during training: BOSS (switch 60K, 8M) vs NoPS (never shared) vs DiCo (desired_snd=1.2 and 3); all cut at 8.04M.
Raw SND values (no EMA), mean +/- std band across the 10 shared seeds (no per-seed lines).
Data: gradps_results/navigation_seed_rerun_60000_<seed>_snd_20261113.json (BOSS),
      gradps_results/navigation_nops_snd_<seed>_20261114.json (NoPS).
      gradps_results/navigation_dico_snd_wandb_20261114.json (DiCo `eval/agents/snd` pulled from wandb,
      gradps_results/navigation_dico_snd3_wandb_20261114.json (DiCo desired_snd=3, job 7205573, same seeds as BOSS/NoPS).
      the 10 DiCo seeds of plot_navigation_shared_split_dico.py -- different seeds than BOSS/NoPS).
Output: navigation_snd_boss_nops.png / .pdf
"""
import glob, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(__file__).resolve().parents[1] / "run_scripts" / "gradps_results"
XMAX = 8_040_000


def load(pattern):
    out = {}
    for f in sorted(glob.glob(str(RES / pattern))):
        r = json.load(open(f))[0]
        out[r["seed"]] = np.array([(fr, s) for fr, s in r["snd_history"] if fr <= XMAX])
    return out


boss = load("navigation_seed_rerun_60000_*_snd_20261113.json")
nops = load("navigation_nops_snd_*_20261114.json")
dico_raw = json.load(open(RES / "navigation_dico_snd_wandb_20261114.json"))
dico = {int(k): np.array([(f, v) for f, v in zip(r["frames"], r["snd"]) if f <= XMAX]) for k, r in dico_raw.items()}
dico3_raw = json.load(open(RES / "navigation_dico_snd3_wandb_20261114.json"))
dico3 = {int(k): np.array([(f, v) for f, v in zip(r["frames"], r["snd"]) if f <= XMAX]) for k, r in dico3_raw.items()}
seeds = sorted(set(boss) & set(nops))
assert len(seeds) == 10, seeds

fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), dpi=170)
for ax, (name, data, color) in zip(axes, [("BOSS (switch 60K)", boss, "#2b6cb0"), ("NoPS (never shared)", nops, "#d9822b"),
                                          ("DiCo (desired SND: 1.2)", dico, "#2f9e5b"),
                                          ("DiCo (desired SND: 3)", dico3, "#8e44ad")]):
    keys = sorted(data) if (data is dico or data is dico3) else seeds
    frames = data[keys[0]][:, 0] / 1e6
    Y = np.stack([data[s][:, 1] for s in keys])
    m, sd = Y.mean(0), Y.std(0)
    ax.fill_between(frames, m - sd, m + sd, color=color, alpha=0.18, lw=0)
    ax.plot(frames, m, color=color, lw=2)
    print(f"{name}: final (last eval <= 8.04M) {Y[:, -1].mean():.3f} ± {Y[:, -1].std(ddof=1):.3f}")
    if data is boss:
        ax.axvline(0.06, color="k", ls=":", lw=1, alpha=0.6)
        ax.text(0.2, 0.15, "split @ 60K", fontsize=8, color="#666")
    ax.set_xlim(0, XMAX / 1e6); ax.set_ylim(0, 12.0 if data is dico3 else 4.0)
    ax.set_title(f"{name}\nmean ± std, {len(keys)} seeds", loc="left", fontsize=9)
    ax.set_xlabel("Frames (M)")
    ax.grid(axis="y", alpha=0.25); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("SND")
fig.tight_layout()
here = Path(__file__).parent
fig.savefig(here / "navigation_snd_boss_nops.png"); fig.savefig(here / "navigation_snd_boss_nops.pdf")
