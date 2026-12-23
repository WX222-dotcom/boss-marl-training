"""Predator-prey (simple_tag)/IPPO, prey frozen after 3M frames: FuPS vs. NoPS vs. BOSS vs. DiCo,
adversary-group reward, mean +/- std across seeds. Same style/method as
plot_tag_shared_split_dico.py / plot_navigation_shared_split_dico.py (causal EMA(0.9)
per seed before averaging, bands from smoothed per-seed curves, finals from raw
last-5-iteration values, legend "<name> -- final <value>"). Names: see
boss-fups-nops-naming memory note. Campaign: tag-freeze3m-campaign memory note.

Data (all adversary `collection/adversary/reward/reward_mean`):
  - FuPS (10 seeds) / NoPS (10 seeds) / DiCo (7 new seeds): wandb runs from the
    2026-11-13 v100 array jobs 7108825 / 7108826. Run names are parsed from each task's
    log (`run_scripts/tag_freeze3M_{fn,dico}_<jobid>_<task>_20261113.log`).
  - DiCo (3 older seeds 0/1652928404/1115338028): the earlier frozen-prey runs
    (2026-09-10 / 09-26), taken from wandb by run name.
  - BOSS: switch = best final_return in `gradps_results/tag_freeze3M_bo_20261113.json`.
    Pre-split segment = the SAME-SEED FuPS run (seed 1234567 has no FuPS run: its own
    phase-1 wandb run is used, see BOSS_OWN_PHASE1) (identical shared phase, as in
    plot_tag_shared_split_dico.py); phase-2 segment from local JSON `return_history`
    (seed 0: the BO JSON; other seeds: `tag_freeze3M_boss_<switch>_seed<seed>_20261113.json`,
    written by the BOSS array job 7124532). Seeds whose JSON does not exist yet are
    skipped, and the legend shows n.

Output: tag_freeze3M.pdf / .png in this directory.
"""

import glob
import json
import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import wandb
import export_raw

GRAPH_DIR = Path(__file__).resolve().parent
RUN_SCRIPTS = Path(__file__).resolve().parents[1] / "run_scripts"

PROJECT = "heihu999-individual/benchmarl"
FRAMES_PER_ITER = 60_000
N_ITERS = 200
FRAME_GRID = [(i + 1) * FRAMES_PER_ITER for i in range(N_ITERS)]
FREEZE_FRAME = 3_000_000

BO_JSON = RUN_SCRIPTS / "gradps_results" / "tag_freeze3M_bo_20261113.json"

OLD_DICO_FROZEN = {  # earlier frozen-prey DiCo seeds (see plot_tag_shared_split_dico.py history)
    0: "ippo_simple_tag_hetcontrolmlpempirical__f5cdf32d_26_09_10-14_08_23",
    1652928404: "ippo_simple_tag_hetcontrolmlpempirical__1a4cee9f_26_09_26-01_55_08",
    1115338028: "ippo_simple_tag_hetcontrolmlpempirical__1e4ee667_26_09_26-02_41_30",
}

# BOSS seeds with no same-seed FuPS run: use that seed's OWN phase-1 wandb run instead.
BOSS_OWN_PHASE1 = {
    1234567: "ippo_simple_tag_mlp__8c9a9134_26_11_13-18_29_29",
}

# BOSS seeds left out of the figure (seed 0 is the BO's own seed, selected as best of 8 -> biased).
BOSS_EXCLUDE = {0}

REWARD_KEY = "collection/adversary/reward/reward_mean"
FRAMES_KEY = "counters/total_frames"

SHARED_COLOR = "#898781"
NEVER_SHARED_COLOR = "#eb6834"
SPLIT_COLOR = "#2a78d6"
BASELINE_COLOR = "#0b0b0b"
GRID_COLOR = "#e1e0d9"

FIGSIZE_IN = (5.5, 3.1)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def frame_fmt(x, _pos=None):
    if x >= 1e6:
        return f"{x / 1e6:g}M"
    if x >= 1e3:
        return f"{x / 1e3:g}K"
    return f"{x:g}"


def style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SHARED_COLOR)
    ax.spines["bottom"].set_color(SHARED_COLOR)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#52514e", length=2.5)
    ax.xaxis.set_major_formatter(frame_fmt)


def parse_logs():
    """{arm: {seed: wandb_run_name}} from the 2026-11-13 array-job task logs."""
    out = {"FuPS": {}, "NoPS": {}, "DiCo": {}}
    for path in sorted(glob.glob(str(RUN_SCRIPTS / "tag_freeze3M_*_7108825_*_20261113.log"))
                       + glob.glob(str(RUN_SCRIPTS / "tag_freeze3M_dico_7108826_*_20261113.log"))):
        text = Path(path).read_bytes().decode(errors="ignore")
        run = re.search(r"wandb\.ai/\S+/runs/(ippo_simple_tag_\S+)", text)
        seed = re.search(r"seed=(\d+)", text)
        if not (run and seed):
            print(f"skip (no run/seed): {path}")
            continue
        arm = re.search(r"arm=(\w+)", text)
        arm = arm.group(1) if arm else "DiCo"
        out[arm][int(seed.group(1))] = run.group(1)
    return out


def pull_curve(api, run_name):
    runs = list(api.runs(PROJECT, filters={"display_name": run_name}))
    if len(runs) != 1:
        raise RuntimeError(f"{run_name}: expected 1 wandb run, found {len(runs)}")
    rows = [
        r for r in runs[0].scan_history(keys=[REWARD_KEY, FRAMES_KEY], page_size=1000)
        if r.get(REWARD_KEY) is not None and r.get(FRAMES_KEY) is not None
    ]
    rows.sort(key=lambda r: r[FRAMES_KEY])
    return {round(r[FRAMES_KEY]): r[REWARD_KEY] for r in rows}


def to_grid(merged, label, max_missing_frac=0.02):
    missing = [f for f in FRAME_GRID if f not in merged]
    export_raw.record_missing(label, missing)
    if len(missing) > max_missing_frac * len(FRAME_GRID):
        raise RuntimeError(f"{label}: too many missing grid frames ({len(missing)}): {missing[:5]}...")
    if missing:
        kf = np.array(sorted(merged))
        kv = np.array([merged[f] for f in kf])
        for f in missing:
            merged[f] = float(np.interp(f, kf, kv))
    return np.array([merged[f] for f in FRAME_GRID])


EMA_ALPHA = 0.9


def smooth(y, alpha=EMA_ALPHA):
    out = np.empty_like(y, dtype=float)
    out[0] = y[0]
    for i in range(1, len(y)):
        out[i] = alpha * out[i - 1] + (1 - alpha) * y[i]
    return out


def boss_curves(api, fups_curves_by_seed):
    results = json.loads(BO_JSON.read_text())
    best = max(results, key=lambda r: r["final_return"])
    switch = best["switch_frame"]
    curves = {}
    seeds = dict(fups_curves_by_seed)
    for seed, name in BOSS_OWN_PHASE1.items():
        seeds[seed] = {"by_frame": pull_curve(api, name)}
    for seed, pre in seeds.items():
        if seed in BOSS_EXCLUDE:
            continue
        if seed == 0:
            history = best["return_history"]
        else:
            p = RUN_SCRIPTS / "gradps_results" / f"tag_freeze3M_boss_{switch}_seed{seed}_20261113.json"
            if not p.exists():
                continue
            entry = next(r for r in json.loads(p.read_text()) if r["switch_frame"] == switch)
            history = entry["return_history"]
        phase2 = {switch + (i + 1) * FRAMES_PER_ITER: v for i, v in enumerate(history)}
        pre_part = {f: v for f, v in pre["by_frame"].items() if f <= switch}
        curves[seed] = to_grid({**pre_part, **phase2}, f"BOSS seed {seed}")
    return switch, curves


def band(ax, mean, std, color, alpha):
    ax.fill_between(FRAME_GRID, mean - std, mean + std, color=color, alpha=alpha,
                    linewidth=0, zorder=1)


def main():
    api = wandb.Api()
    runs = parse_logs()
    print({k: len(v) for k, v in runs.items()})

    raw = {}  # arm -> {seed: raw curve on grid}
    fups_by_frame = {}
    for arm in ("FuPS", "NoPS", "DiCo"):
        raw[arm] = {}
        for seed, name in runs[arm].items():
            by_frame = pull_curve(api, name)
            raw[arm][seed] = to_grid(dict(by_frame), f"{arm} seed {seed}")
            if arm == "FuPS":
                fups_by_frame[seed] = {"by_frame": by_frame}
    for seed, name in OLD_DICO_FROZEN.items():
        if seed in raw["DiCo"]:
            continue
        raw["DiCo"][seed] = to_grid(dict(pull_curve(api, name)), f"old DiCo seed {seed}")

    switch, raw["BOSS"] = boss_curves(api, fups_by_frame)

    if export_raw.enabled():
        export_raw.dump("tag", {m: (list(raw[m]), np.stack(list(raw[m].values()))) for m in ("BOSS", "DiCo", "NoPS", "FuPS")}, FRAME_GRID)
        return

    spec = [
        ("FuPS", SHARED_COLOR, 1.2, "--", "Full parameter sharing (FuPS)", 0.12, 2),
        ("NoPS", NEVER_SHARED_COLOR, 1.2, "-.", "No parameter sharing (NoPS)", 0.12, 2),
        ("DiCo", BASELINE_COLOR, 1.3, "-", "DiCo (desired_snd=0.6)", 0.12, 3),
        ("BOSS", SPLIT_COLOR, 1.5, "-", f"BOSS (switch @ {frame_fmt(switch)})", 0.15, 4),
    ]
    fig, ax = plt.subplots(figsize=FIGSIZE_IN)
    for arm, color, lw, ls, label, alpha, z in spec:
        curves = np.stack(list(raw[arm].values()))
        sm = np.stack([smooth(c) for c in curves])
        mean, std = sm.mean(axis=0), sm.std(axis=0)
        final = curves[:, -5:].mean(axis=1)
        band(ax, mean, std, color, alpha)
        kw = {"dashes": (4, 2)} if ls == "--" else {}
        ax.plot(FRAME_GRID, mean, color=color, linewidth=lw, linestyle=ls, zorder=z,
                label=f"{label}, n={len(curves)} — final {final.mean():.4f}", **kw)
        print(f"{arm}: n={len(final)} mean={final.mean():.4f} "
              f"sd={final.std(ddof=1) if len(final) > 1 else float('nan'):.4f} "
              f"seeds={dict(zip(raw[arm].keys(), np.round(final, 4).tolist()))}")
    ax.axvline(FREEZE_FRAME, color=BASELINE_COLOR, linestyle=":", linewidth=0.8, alpha=0.5, zorder=2)
    ax.axvline(switch, color=SPLIT_COLOR, linestyle=":", linewidth=0.9, alpha=0.6, zorder=2)

    ax.set_xlim(0, 12_000_000)
    ymax = max(ax.get_ylim()[1], 0)
    ax.set_ylim(0, ymax * 1.45)  # headroom for the legend
    ax.set_xlabel("Training frames")
    ax.set_ylabel("Adversary reward per agent, per step")
    ax.set_title("Predator-prey/IPPO, prey frozen @ 3M: FuPS vs. NoPS vs. BOSS vs. DiCo",
                 loc="left", pad=6)
    style_axis(ax)
    legend = ax.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor=GRID_COLOR,
                       fancybox=False, handlelength=1.6, handletextpad=0.5,
                       borderaxespad=0.4, labelspacing=0.5)
    legend.get_frame().set_linewidth(0.6)
    fig.tight_layout()
    fig.savefig(GRAPH_DIR / "tag_freeze3M.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(GRAPH_DIR / "tag_freeze3M.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved {GRAPH_DIR / 'tag_freeze3M.png'}")


if __name__ == "__main__":
    main()
