"""Simple_tag/IPPO: FuPS vs. BOSS vs. DiCo, adversary-group reward, mean +/- std across
seeds where more than one seed exists. Same style/method as
plot_dispersion_shared_split_dico.py / plot_navigation_shared_split_dico.py -- see
those files' docstrings for the general approach (causal EMA smoothing, mean/std
computed pre-smoothing from raw data, finals from raw last-5-iteration values, legend
format "<name> -- final <value>"). See boss-fups-nops-naming memory note for
BOSS/FuPS/NoPS.

**2026-09-26 rebuild: added BOSS + DiCo seed reruns, mean+/-std bands.**

**NO NoPS curve, still** (unchanged from the original version of this figure): no run
exists with share_policy_params=False from frame 0 for this task, and the closest
candidate (the BO campaign's own switch=60,000 evaluation) is the WORST of its 8-point
search -- not a reasonable "never shared" stand-in. Skipped per the user's original
explicit choice, not revisited this pass.

**wandb run-name collision hit while gathering the 2 new BOSS seeds' data**: both
seed reruns' post-split phase named their wandb run `tag_bo_7260000_run0_split`
(run index, not seed, baked into the name by `bo_split_point_tag.py`'s reused-script
convention) -- wandb only has ONE run object under that name (config seed=2103930923,
the second one launched), so seed 279491636's post-split wandb history was silently
overwritten/never-created-as-separate the same way [[dispersion-seed-reruns]] warned
about branch-folder clobbering for checkpoints. Worked around by pulling BOTH new
BOSS seeds' phase-2 segments from their own local results JSON instead
(`gradps_results/tag_seed_rerun_7260000_seed<seed>_20260925.json`'s `return_history`
field -- the adversary-only per-iteration history, written by the campaign's own
`ReturnTrackerCallback` directly, independent of wandb) -- consistent with how seed 0's
phase-2 segment already came from the original campaign's local JSON
(`tag_bo_results_20260921.json`) for the same reason (that campaign predates all this
and was never revisited to check wandb). All three BOSS seeds' phase-2 segments now
come from local JSON uniformly, mirroring [[navigation-dispersion-figures-boss-naming]]'s
navigation fix for a similar wandb-reliability problem.

**DiCo console progress bar is a red herring for this task, do not use it**: `mean
return = 0.0` prints for literally every iteration of every DiCo run here (checked:
102 prints, single unique value 0.0). Not a crash or bug -- simple_tag is zero-sum
(adversary reward ~+0.6, prey/"agents" reward ~-0.6), and the plain `run_tag_ippo.py`
launcher's console metric is `Experiment.mean_return`, the naive average over BOTH
groups, which cancels to ~0 by construction regardless of how well either side plays.
The real signal is each run's own `collection/adversary/reward/reward_mean` in wandb,
which is what's actually plotted here (same key `bo_split_point_tag.py` already uses
as its BO objective, see tag-split-experiments memory note).

Runs/data used:
  - FuPS, seed 0 only: wandb run `ippo_simple_tag_mlp__1d9ac5b8_26_09_10-14_59_44`,
    full 12,000,000-frame run.
  - BOSS (switch @ 7,260,000), 3 seeds, each: 1-point-per-iteration pre-split segment
    from that seed's own phase-1 wandb run, phase-2 from local JSON (see collision note
    above):
      seed 0: pre-split from FuPS's own run (same seed, same share_policy_params=True
        for that stretch); phase-2 from `tag_bo_results_20260921.json`, entry
        switch_frame=7260000 (final_return=0.6785).
      seed 279491636: pre-split from wandb run
        `ippo_simple_tag_mlp__47eaf2a0_26_09_25-23_41_40`; phase-2 from
        `tag_seed_rerun_7260000_seed279491636_20260925.json` (final_return=0.5621).
      seed 2103930923: pre-split from wandb run
        `ippo_simple_tag_mlp__75d648b3_26_09_26-00_45_35`; phase-2 from
        `tag_seed_rerun_7260000_seed2103930923_20260925.json` (final_return=0.5356).
  - DiCo (desired_snd=0.6), 3 seeds, all straight from wandb (no collision, all
    12,000,000-frame full runs, 200 points each):
      seed 0: `ippo_simple_tag_hetcontrolmlpempirical__f5cdf32d_26_09_10-14_08_23`
        (final 0.5225 under the adversary-only metric -- NOT the "DiCo 50.8" figure in
        tag-split-experiments memory note, which used the flawed both-groups metric).
      seed 1652928404: `ippo_simple_tag_hetcontrolmlpempirical__1a4cee9f_26_09_26-01_55_08`
        (final 0.6147).
      seed 1115338028: `ippo_simple_tag_hetcontrolmlpempirical__1e4ee667_26_09_26-02_41_30`
        (final 0.5992).

Notable result (unlike dispersion/navigation, where BOSS clearly beat DiCo): BOSS mean
~0.592, DiCo mean ~0.579 across these 3-seed sets -- close, not a clean win either way.

**2026-11-11: DiCo replaced with 10 NO-FREEZE seeds** (`simple_tag_freeze_policy=False`,
2026-11-10, `run_scripts/run_tag_dico_nofreeze_seeds.sh`), fixing the inconsistency that the
old DiCo runs froze the prey after 3M frames while BOSS ran full self-play. The 3 old
frozen DiCo seeds (final ~0.48/0.60/0.56) are no longer plotted. Last-5-iteration means of
the new seeds: see the printed summary at the end of main().

Output: tag_shared_split_dico.pdf / .png in this directory.
"""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import wandb

GRAPH_DIR = Path(__file__).resolve().parent
RUN_SCRIPTS = Path(__file__).resolve().parents[1] / "run_scripts"

PROJECT = "heihu999-individual/benchmarl"
SHARED_RUN = "ippo_simple_tag_mlp__1d9ac5b8_26_09_10-14_59_44"

SPLIT_FRAME = 7_260_000
FRAMES_PER_ITER = 60_000
N_ITERS = 200
FRAME_GRID = [(i + 1) * FRAMES_PER_ITER for i in range(N_ITERS)]

BO_RESULTS_JSON = RUN_SCRIPTS / "gradps_results" / "tag_bo_results_20260921.json"

# BOSS (switch @ 7,260,000): one (pre_split_run, phase2 source) pair per seed. Every
# seed's phase-2 segment comes from a local JSON (never wandb -- see module docstring's
# run-name-collision note).
SPLIT_SEEDS = {
    0: {"pre_split_run": SHARED_RUN, "phase2_json": BO_RESULTS_JSON, "phase2_seed_key": None},
    279491636: {
        "pre_split_run": "ippo_simple_tag_mlp__47eaf2a0_26_09_25-23_41_40",
        "phase2_json": RUN_SCRIPTS / "gradps_results" / "tag_seed_rerun_7260000_seed279491636_20260925.json",
        "phase2_seed_key": 279491636,
    },
    2103930923: {
        "pre_split_run": "ippo_simple_tag_mlp__75d648b3_26_09_26-00_45_35",
        "phase2_json": RUN_SCRIPTS / "gradps_results" / "tag_seed_rerun_7260000_seed2103930923_20260925.json",
        "phase2_seed_key": 2103930923,
    },
}

# DiCo (desired_snd=0.6), prey freeze OFF (simple_tag_freeze_policy=False), 10 seeds,
# full 12,000,000-frame runs from the 2026-11-10 driver run_tag_dico_nofreeze_seeds.sh.
# Replaces the earlier 3 seeds, which ran with the prey frozen after 3M frames (unlike
# BOSS, which is full self-play) -- those seeds scored ~0.55 vs ~0.14 here.
DICO_SEEDS = {
    0: "ippo_simple_tag_hetcontrolmlpempirical__1a3ff862_26_11_10-12_15_32",
    1652928404: "ippo_simple_tag_hetcontrolmlpempirical__f03203a7_26_11_10-12_15_47",
    1115338028: "ippo_simple_tag_hetcontrolmlpempirical__1c5dffb8_26_11_10-12_16_07",
    424242: "ippo_simple_tag_hetcontrolmlpempirical__e17560e0_26_11_10-12_16_27",
    1357911: "ippo_simple_tag_hetcontrolmlpempirical__5e629176_26_11_10-12_16_47",
    2468101: "ippo_simple_tag_hetcontrolmlpempirical__30247f90_26_11_10-12_17_07",
    987654321: "ippo_simple_tag_hetcontrolmlpempirical__f8ac260e_26_11_10-12_17_27",
    55555: "ippo_simple_tag_hetcontrolmlpempirical__af623d82_26_11_10-12_17_46",
    31415926: "ippo_simple_tag_hetcontrolmlpempirical__e808638d_26_11_10-12_18_07",
    271828183: "ippo_simple_tag_hetcontrolmlpempirical__fe62f899_26_11_10-12_18_27",
}

REWARD_KEY = "collection/adversary/reward/reward_mean"
FRAMES_KEY = "counters/total_frames"

SHARED_COLOR = "#898781"
SPLIT_COLOR = "#2a78d6"
BASELINE_COLOR = "#0b0b0b"
GRID_COLOR = "#e1e0d9"
TEXT_COLOR = "#0b0b0b"

FIGSIZE_IN = (5.5, 3.1)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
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


def pull_curve(api, run_name: str):
    """(frames, reward) sorted by frame, straight from the wandb API."""
    run = next(r for r in api.runs(PROJECT) if r.name == run_name)
    rows = [
        row for row in run.scan_history(keys=[REWARD_KEY, FRAMES_KEY], page_size=1000)
        if row.get(REWARD_KEY) is not None and row.get(FRAMES_KEY) is not None
    ]
    rows.sort(key=lambda r: r[FRAMES_KEY])
    frames = [r[FRAMES_KEY] for r in rows]
    reward = [r[REWARD_KEY] for r in rows]
    return frames, reward


def pull_curve_on_grid(api, run_name: str):
    frames, reward = pull_curve(api, run_name)
    return {round(f): r for f, r in zip(frames, reward)}


def fill_missing_grid_points(merged: dict, label: str, max_missing_frac=0.02):
    missing = [f for f in FRAME_GRID if f not in merged]
    if len(missing) > max_missing_frac * len(FRAME_GRID):
        raise RuntimeError(f"{label}: too many missing grid frames ({len(missing)}): {missing[:5]}...")
    if missing:
        known_frames = np.array(sorted(merged))
        known_values = np.array([merged[f] for f in known_frames])
        for f in missing:
            merged[f] = float(np.interp(f, known_frames, known_values))
    return np.array([merged[f] for f in FRAME_GRID])


def load_phase2_from_json(path: Path, seed_key):
    """(frames, reward) for a BOSS phase-2-only history -- local JSON only, both for
    seed 0 (keyed by switch_frame, the original campaign) and for the reruns (keyed by
    seed) -- see module docstring's wandb run-name-collision note for why."""
    results = json.loads(path.read_text())
    if seed_key is None:
        entry = next(r for r in results if r["switch_frame"] == SPLIT_FRAME)
    else:
        entry = next(r for r in results if r["seed"] == seed_key)
    history = entry["return_history"]
    frames = [SPLIT_FRAME + (i + 1) * FRAMES_PER_ITER for i in range(len(history))]
    return frames, history


def build_split_seed_curve(api, seed: int, cfg: dict):
    """Full 0->12,000,000-frame curve for one BOSS seed, reindexed onto FRAME_GRID."""
    pre_split_by_frame = pull_curve_on_grid(api, cfg["pre_split_run"])
    phase2_frames, phase2_reward = load_phase2_from_json(cfg["phase2_json"], cfg["phase2_seed_key"])
    phase2_by_frame = {round(f): r for f, r in zip(phase2_frames, phase2_reward)}
    merged = {**pre_split_by_frame, **phase2_by_frame}
    return fill_missing_grid_points(merged, f"BOSS seed {seed}")


def build_dico_seed_curve(api, run_name: str):
    """Full curve for one DiCo seed, reindexed onto FRAME_GRID."""
    by_frame = pull_curve_on_grid(api, run_name)
    return fill_missing_grid_points(dict(by_frame), f"DiCo run {run_name}")


EMA_ALPHA = 0.9  # y_t = alpha * y_{t-1} + (1 - alpha) * x_t


def smooth(y: np.ndarray, alpha: float = EMA_ALPHA) -> np.ndarray:
    """Causal EMA -- see plot_dispersion_shared_split_dico.py's smooth() docstring for
    why causal (not centered) and why this is cosmetic only, not used for final stats."""
    out = np.empty_like(y, dtype=float)
    out[0] = y[0]
    for i in range(1, len(y)):
        out[i] = alpha * out[i - 1] + (1 - alpha) * y[i]
    return out


def main():
    api = wandb.Api()

    shared_frames, shared_reward = pull_curve(api, SHARED_RUN)

    split_curves_raw = np.stack([
        build_split_seed_curve(api, seed, cfg) for seed, cfg in SPLIT_SEEDS.items()
    ])  # (3, N_ITERS)
    dico_curves_raw = np.stack([
        build_dico_seed_curve(api, run_name) for run_name in DICO_SEEDS.values()
    ])  # (3, N_ITERS)

    split_final = split_curves_raw[:, -5:].mean(axis=1).mean()
    dico_final = dico_curves_raw[:, -5:].mean(axis=1).mean()

    split_curves = np.stack([smooth(c) for c in split_curves_raw])
    dico_curves = np.stack([smooth(c) for c in dico_curves_raw])
    split_mean, split_std = split_curves.mean(axis=0), split_curves.std(axis=0)
    dico_mean, dico_std = dico_curves.mean(axis=0), dico_curves.std(axis=0)
    shared_smooth = smooth(np.array(shared_reward))

    fig, ax = plt.subplots(figsize=FIGSIZE_IN)

    ax.fill_between(FRAME_GRID, dico_mean - dico_std, dico_mean + dico_std,
                     color=BASELINE_COLOR, alpha=0.12, linewidth=0, zorder=1)
    ax.fill_between(FRAME_GRID, split_mean - split_std, split_mean + split_std,
                     color=SPLIT_COLOR, alpha=0.15, linewidth=0, zorder=1)

    ax.plot(shared_frames, shared_smooth, color=SHARED_COLOR, linewidth=1.2,
            linestyle="--", dashes=(4, 2),
            label=f"Full parameter sharing (FuPS) — final {shared_smooth[-1]:.4f}", zorder=2)
    ax.plot(FRAME_GRID, dico_mean, color=BASELINE_COLOR, linewidth=1.3,
            label=f"DiCo (desired_snd=0.6, no prey freeze, n={len(dico_curves)}) — final {dico_final:.4f}", zorder=3)
    ax.plot(FRAME_GRID, split_mean, color=SPLIT_COLOR, linewidth=1.5,
            label=f"BOSS (switch @ {frame_fmt(SPLIT_FRAME)}, n={len(split_curves)}) — final {split_final:.4f}", zorder=4)
    ax.axvline(SPLIT_FRAME, color=SPLIT_COLOR, linestyle=":", linewidth=0.9, alpha=0.6, zorder=2)

    ax.set_xlim(0, 12_000_000)
    ax.set_ylim(0, 0.88)  # headroom so the legend clears the FuPS/BOSS curves (~0.65 max)
    ax.set_xlabel("Training frames")
    ax.set_ylabel("Adversary reward per agent, per step")
    ax.set_title(
        "Simple_tag/IPPO: FuPS vs. BOSS vs. DiCo (adversary reward)",
        loc="left", pad=6,
    )
    style_axis(ax)
    legend = ax.legend(
        loc="upper left", frameon=True, framealpha=0.9, edgecolor=GRID_COLOR,
        fancybox=False, handlelength=1.6, handletextpad=0.5, borderaxespad=0.4,
        labelspacing=0.5,
    )
    legend.get_frame().set_linewidth(0.6)

    fig.tight_layout()
    fig.savefig(GRAPH_DIR / "tag_shared_split_dico.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(GRAPH_DIR / "tag_shared_split_dico.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    for name, arr in (("BOSS", split_curves_raw), ("DiCo no-freeze", dico_curves_raw)):
        f5 = arr[:, -5:].mean(axis=1)
        print(f"{name}: n={len(f5)} mean={f5.mean():.4f} sd={f5.std(ddof=1):.4f} seeds={np.round(f5, 4).tolist()}")
    print(f"Saved figure to {GRAPH_DIR / 'tag_shared_split_dico.pdf'} and .png")


if __name__ == "__main__":
    main()
