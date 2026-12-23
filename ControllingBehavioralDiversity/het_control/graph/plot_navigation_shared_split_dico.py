"""Navigation/IPPO: FuPS vs. NoPS vs. BOSS vs. DiCo, per-agent reward, mean +/- std
across seeds. Same style/method as plot_dispersion_shared_split_dico.py -- see that
file's docstring for the general approach (causal EMA smoothing, mean/std computed
pre-smoothing, finals from raw data). See boss-fups-nops-naming memory note for what
FuPS/NoPS/BOSS stand for.

**2026-11-08: rebuilt to 5 seeds per case**, per reviewer feedback requiring >=5 seeds
per case. Every one of the four cases (BOSS, FuPS, NoPS, DiCo) now has 5 seeds and gets
a mean +/- std band -- FuPS/NoPS are no longer single dashed/dash-dot lines.

**2026-11-08, later same day: DiCo's seed 988769342 dropped as an outlier**, replaced
with a fresh seed=0 run. 988769342 had final return -0.0017, a genuine training failure
diagnosed to a real instability in the DiCo scaling formula itself: `estimated_snd`
(unscaled) drifting down through `desired_snd=1.2` mid-training causes
`scaling_ratio = desired_snd/estimated_snd` to spike toward infinity (confirmed via
wandb diagnostics on a different seed-0 run, where `scaling_ratio` went 0.07 -> 7.7 in
6 iterations as `estimated_snd` crossed 1.2, crashing reward 0.022 -> 0.0008 before
recovering) -- see navigation-dico-snd-instability memory note. Rather than leave DiCo
at 4 seeds, a fresh seed=0 run was launched under the CURRENT protocol (desired_snd=1.2,
max_n_frames=8,000,000, reward_mean metric) -- the only PRE-EXISTING seed=0 DiCo run is
from the old episode_reward_mean era and still isn't comparable, so this is a genuinely
new data point, not a reuse. Still
truncated to the same common 8,040,000-frame horizon as the 2026-09-26 version: every
seed in every group reaches at least this far, and navigation's seed budgets are NOT
all equal to each other (BOSS seed 0 ran 12,000,000 frames vs. its reruns' 8,040,000;
FuPS's native budget is 12,000,000, NoPS's is 10,020,000 -- a pre-existing mismatch
between those two, not introduced by this rebuild). Rather than extend any one seed's
band past where the others in its group stop, every curve here is truncated to the
shortest common horizon, 8,040,000 frames (134 iterations). No curve shows data past
what every seed in its own group reached.

**wandb data-loss bug** (documented in navigation-seed-reruns memory: eval+video
logging races the training-log step counter and silently drops most training-metric
points) affects some of these runs' wandb dashboards but never the saved numbers.
Worked around throughout by pulling BOSS's and FuPS/NoPS's per-iteration histories
from local JSON (`ReturnTrackerCallback` writing directly off `Experiment.mean_return`,
never through wandb) for every seed that has one. DiCo's seeds are pulled from wandb
as usual (not hit badly enough by the bug to matter, confirmed clean in all 5 runs).

Runs/data used:
  - FuPS: seed 0 from wandb run `ippo_navigation_mlp__4429cedb_26_09_12-00_18_12`
    (12,000,000-frame budget, truncated to <=8,040,000); seeds 1547025972, 2067498408,
    348058545, 1100342362 (also a 12,000,000-frame budget, matching seed 0) from local
    JSON `gradps_results/navigation_baseline_extremes_20261107.json`.
  - NoPS: seed 0 from wandb run `ippo_navigation_mlp__efa2a43c_25_12_07-23_07_08`
    (10,020,000-frame budget, truncated); seeds 31867281, 913421326, 185950849,
    1304565575 (also a 10,020,000-frame budget, matching seed 0) from the same local
    JSON.
  - BOSS (switch @ 60,000), 5 seeds, each: 1-point pre-split segment from that seed's
    own phase-1 wandb run, then phase-2 from a local JSON (never wandb, for any seed):
      seed 0: pre-split from FuPS's own frame=60,000 point; phase-2 from
        `gradps_results/navigation_bo_results_20260915.json` entry switch_frame=60000,
        first 133 of 199 points.
      seed 1586795460: pre-split `ippo_navigation_mlp__931d67be_26_09_25-20_03_38`;
        phase-2 from `gradps_results/navigation_seed_rerun_60000_20260925.json`.
      seed 1424223177: pre-split `ippo_navigation_mlp__7c2c32f0_26_09_25-20_27_35`;
        phase-2 from the same JSON.
      seed 432140153: pre-split `ippo_navigation_mlp__0a32b71f_26_11_07-23_01_24`;
        phase-2 from the same JSON (seed added 2026-11-07).
      seed 1266478035: pre-split `ippo_navigation_mlp__598f6d60_26_11_07-23_19_53`;
        phase-2 from the same JSON (seed added 2026-11-07).
  - DiCo (desired_snd=1.2), 5 seeds, all from wandb:
      seed 0: `ippo_navigation_hetcontrolmlpempirical__1ae18f53_26_11_08-21_12_34`
        (NEW run, added 2026-11-08, replacing dropped outlier seed 988769342)
      seed 118121262: `ippo_navigation_hetcontrolmlpempirical__7aa0af40_26_09_25-21_49_22`
      seed 1737553914: `ippo_navigation_hetcontrolmlpempirical__82dac24f_26_09_25-22_55_19`
      seed 1853109952: `ippo_navigation_hetcontrolmlpempirical__d5ed276f_26_09_25-22_24_28`
        (an earlier note wrongly called this seed "abandoned"; the run actually
        completed cleanly, see navigation-dico-baseline memory correction)
      seed 727088138: `ippo_navigation_hetcontrolmlpempirical__851eb367_26_11_08-02_15_21`
    DROPPED (outlier, see above): seed 988769342.
    DROPPED (not comparable): the old `episode_reward_mean`-era, 10,000,000-frame
    seed-0 run -- see navigation-dico-baseline memory note.

**2026-11-11: extra seeds from Slurm arrays 6651583 (`nav10`) and 6578562 added; BOSS
seed 0 EXCLUDED (user request).** BOSS is now 9 seeds: the 4 earlier reruns
(1586795460, 1424223177, 432140153, 1266478035) plus 5 new seeds (1949915548,
1718374922, 671859555, 1619939567, 1884520155) whose phase-2 comes from
`gradps_results/navigation_seed_rerun_60000_<seed>_20261110.json` and whose 1-point
pre-split segment comes from the phase-1 wandb run named in `SPLIT_SEEDS`. FuPS and NoPS
are now 10 seeds each (seed 0 + 4 from 2026-11-07 + 5 new from
`gradps_results/navigation_baseline_<FuPS|NoPS>_<seed>_20261110.json`). DiCo unchanged
(5).

**2026-11-13: BOSS now 10 seeds** (see SPLIT_SEEDS: seed 1636751290 from the BOSS+SND
array 7099751; seed 0 stays excluded).

**2026-11-14: added DiCo desired_snd=3 (10 seeds, DICO3_SEEDS).**

**2026-11-13: DiCo now 10 seeds** -- +5 from ~/test/dico-test (561306696, 906769520,
331074794, 866173655, 251467796; see DICO_SEEDS). Same 8,040,000-frame truncation.

Output: navigation_shared_split_dico.pdf / .png in this directory.
"""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import wandb
import export_raw

GRAPH_DIR = Path(__file__).resolve().parent
RUN_SCRIPTS = Path(__file__).resolve().parents[1] / "run_scripts"

PROJECT = "heihu999-individual/benchmarl"
SHARED_RUN = "ippo_navigation_mlp__4429cedb_26_09_12-00_18_12"
NEVER_SHARED_RUN = "ippo_navigation_mlp__efa2a43c_25_12_07-23_07_08"

SPLIT_FRAME = 60_000
FRAMES_PER_ITER = 60_000
HORIZON_FRAMES = 8_040_000  # shortest common budget across every seed used here
N_ITERS = HORIZON_FRAMES // FRAMES_PER_ITER  # 134
FRAME_GRID = [(i + 1) * FRAMES_PER_ITER for i in range(N_ITERS)]

BO_RESULTS_JSON = RUN_SCRIPTS / "gradps_results" / "navigation_bo_results_20260915.json"
SEED_RERUN_JSON = RUN_SCRIPTS / "gradps_results" / "navigation_seed_rerun_60000_20260925.json"
BASELINE_EXTREMES_JSON = RUN_SCRIPTS / "gradps_results" / "navigation_baseline_extremes_20261107.json"

# BOSS (switch @ 60,000): one (pre_split_run, phase2 source) pair per seed. Every
# seed's phase-2 segment comes from a local JSON (never wandb -- see module docstring).
SPLIT_SEEDS = {
    1586795460: {"pre_split_run": "ippo_navigation_mlp__931d67be_26_09_25-20_03_38",
                 "phase2_json": SEED_RERUN_JSON, "phase2_seed_key": 1586795460},
    1424223177: {"pre_split_run": "ippo_navigation_mlp__7c2c32f0_26_09_25-20_27_35",
                 "phase2_json": SEED_RERUN_JSON, "phase2_seed_key": 1424223177},
    432140153: {"pre_split_run": "ippo_navigation_mlp__0a32b71f_26_11_07-23_01_24",
                "phase2_json": SEED_RERUN_JSON, "phase2_seed_key": 432140153},
    1266478035: {"pre_split_run": "ippo_navigation_mlp__598f6d60_26_11_07-23_19_53",
                 "phase2_json": SEED_RERUN_JSON, "phase2_seed_key": 1266478035},
}
# 2026-11-10 `nav10` array (job 6651583, tasks 0-4): one phase-1 wandb run + one JSON per seed.
for _seed, _run in {
    1949915548: "ippo_navigation_mlp__f4d9fa58_26_11_10-11_51_17",
    1718374922: "ippo_navigation_mlp__1904e8a3_26_11_10-12_02_17",
    671859555: "ippo_navigation_mlp__88912d6c_26_11_10-12_04_48",
    1619939567: "ippo_navigation_mlp__f12514a2_26_11_10-12_07_33",
    1884520155: "ippo_navigation_mlp__ea98f5dc_26_11_10-12_21_16",
}.items():
    SPLIT_SEEDS[_seed] = {
        "pre_split_run": _run,
        "phase2_json": RUN_SCRIPTS / "gradps_results" / f"navigation_seed_rerun_60000_{_seed}_20261110.json",
        "phase2_seed_key": _seed,
    }

# 2026-11-13: +1 seed (BOSS -> 10) from the BOSS+SND array (job 7099751, task 1). Same protocol
# as the nav10 seeds; the only difference is PlainMlpSndCallback, which only reads.
SPLIT_SEEDS[1636751290] = {
    "pre_split_run": "ippo_navigation_mlp__987374c5_26_11_13-08_50_39",
    "phase2_json": RUN_SCRIPTS / "gradps_results" / "navigation_seed_rerun_60000_1636751290_snd_20261113.json",
    "phase2_seed_key": 1636751290,
}

# DiCo (desired_snd=1.2): old pre-redefinition seed 0 excluded (not comparable -- see
# module docstring). Seed 988769342 excluded as an outlier (2026-11-08): final return
# -0.0017, a genuine training failure diagnosed to the desired_snd scaling-ratio
# singularity (estimated_snd crossing below desired_snd mid-training causes an unbounded
# scaling_ratio spike -- see navigation-dico-snd-instability memory note) rather than a
# representative sample. Replaced with a fresh, directly comparable seed=0 run (same
# desired_snd=1.2, max_n_frames=8,000,000, current reward_mean metric -- confirmed via
# wandb config diff against the old non-comparable seed=0 run).
DICO_SEEDS = {
    0: "ippo_navigation_hetcontrolmlpempirical__1ae18f53_26_11_08-21_12_34",
    118121262: "ippo_navigation_hetcontrolmlpempirical__7aa0af40_26_09_25-21_49_22",
    1737553914: "ippo_navigation_hetcontrolmlpempirical__82dac24f_26_09_25-22_55_19",
    1853109952: "ippo_navigation_hetcontrolmlpempirical__d5ed276f_26_09_25-22_24_28",
    727088138: "ippo_navigation_hetcontrolmlpempirical__851eb367_26_11_08-02_15_21",
    # 2026-11-13: +5 seeds from ~/test/dico-test (Slurm array 6650979, desired_snd=1.2,
    # 10.02M-frame budget, truncated to HORIZON_FRAMES). That tree's progress-bar
    # mean_return is the OLD episode_reward_mean, but collection/agents/reward/reward_mean
    # (what this plot reads) is logged identically in both trees. All 167/167 points present.
    561306696: "ippo_navigation_hetcontrolmlpempirical__711a89a2_26_11_10-12_14_31",
    906769520: "ippo_navigation_hetcontrolmlpempirical__8975fbeb_26_11_10-18_37_44",
    331074794: "ippo_navigation_hetcontrolmlpempirical__4abdb78e_26_11_10-18_37_44",
    866173655: "ippo_navigation_hetcontrolmlpempirical__88407a28_26_11_10-18_43_38",
    251467796: "ippo_navigation_hetcontrolmlpempirical__f10c704f_26_11_10-18_43_38",
}

# 2026-11-14: DiCo with desired_snd=3 (job 7205573, max_n_frames=8,040,000, same 10 seeds as
# BOSS/NoPS SND runs). All from wandb; all 134/134 iterations present.
DICO3_SEEDS = {
    1641584676: "ippo_navigation_hetcontrolmlpempirical__aca6a6c8_26_11_14-09_44_55",
    1636751290: "ippo_navigation_hetcontrolmlpempirical__d46206e0_26_11_14-10_19_01",
    729152244: "ippo_navigation_hetcontrolmlpempirical__de840841_26_11_14-10_52_38",
    1434345779: "ippo_navigation_hetcontrolmlpempirical__8cfee73d_26_11_14-10_54_49",
    1685995987: "ippo_navigation_hetcontrolmlpempirical__5c4b168c_26_11_14-11_10_16",
    159788967: "ippo_navigation_hetcontrolmlpempirical__89d0337e_26_11_14-11_30_11",
    455576618: "ippo_navigation_hetcontrolmlpempirical__548444e7_26_11_14-11_34_07",
    345151451: "ippo_navigation_hetcontrolmlpempirical__947a7f66_26_11_14-11_47_38",
    1121453046: "ippo_navigation_hetcontrolmlpempirical__6b96fcbf_26_11_14-11_59_21",
    1892897107: "ippo_navigation_hetcontrolmlpempirical__746c38a1_26_11_14-12_10_53",
}

# FuPS / NoPS: seed 0 (wandb run name) plus 4 new seeds pulled from local JSON.
FUPS_SEED0_RUN = SHARED_RUN
NOPS_SEED0_RUN = NEVER_SHARED_RUN
FUPS_NEW_SEEDS = [1547025972, 2067498408, 348058545, 1100342362]
NOPS_NEW_SEEDS = [31867281, 913421326, 185950849, 1304565575]
# 2026-11-10 seeds (one JSON per seed: gradps_results/navigation_baseline_<name>_<seed>_20261110.json)
EXTREME_NOV10_SEEDS = [1170317491, 1675692903, 1878829831, 1949915548, 2073289093]

REWARD_KEY = "collection/agents/reward/reward_mean"
FRAMES_KEY = "counters/total_frames"

SHARED_COLOR = "#898781"
NEVER_SHARED_COLOR = "#eb6834"
SPLIT_COLOR = "#2a78d6"
BASELINE_COLOR = "#0b0b0b"
DICO3_COLOR = "#8e44ad"
GRID_COLOR = "#e1e0d9"
TEXT_COLOR = "#0b0b0b"

FIGSIZE_IN = (5.5, 3.6)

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
    """(frames, reward) sorted by frame, straight from the wandb API -- no local files."""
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
    """Linearly interpolate any FRAME_GRID point wandb's scan_history dropped."""
    missing = [f for f in FRAME_GRID if f not in merged]
    export_raw.record_missing(label, missing)
    if len(missing) > max_missing_frac * len(FRAME_GRID):
        raise RuntimeError(f"{label}: too many missing grid frames ({len(missing)}): {missing[:5]}...")
    if missing:
        known_frames = np.array(sorted(merged))
        known_values = np.array([merged[f] for f in known_frames])
        for f in missing:
            merged[f] = float(np.interp(f, known_frames, known_values))
    return np.array([merged[f] for f in FRAME_GRID])


def load_phase2_from_json(path: Path, seed_key):
    """(frames, reward) for a BOSS phase-2-only history, local JSON only -- either the
    original campaign's single seed-0 entry (seed_key=None, keyed by switch_frame) or a
    seed-rerun entry (seed_key=that seed, keyed by seed)."""
    results = json.loads(path.read_text())
    if seed_key is None:
        entry = next(r for r in results if r["switch_frame"] == SPLIT_FRAME)
    else:
        entry = next(r for r in results if r["seed"] == seed_key)
    history = entry["return_history"]
    frames = [SPLIT_FRAME + (i + 1) * FRAMES_PER_ITER for i in range(len(history))]
    return frames, history


def load_full_curve_from_json(path: Path, name: str, seed: int):
    """(frames, reward) for a FuPS/NoPS seed's FULL run (no split, no phase1/phase2
    split), local JSON only -- navigation_baseline_extremes.py's ReturnTrackerCallback
    history, one entry per (name, seed)."""
    results = json.loads(path.read_text())
    entry = next(r for r in results if r["name"] == name and r["seed"] == seed)
    history = entry["return_history"]
    frames = [(i + 1) * FRAMES_PER_ITER for i in range(len(history))]
    return frames, history


def build_split_seed_curve(api, seed: int, cfg: dict):
    """Full 0->HORIZON_FRAMES curve for one BOSS seed, reindexed onto FRAME_GRID."""
    pre_split_by_frame = pull_curve_on_grid(api, cfg["pre_split_run"])
    phase2_frames, phase2_reward = load_phase2_from_json(cfg["phase2_json"], cfg["phase2_seed_key"])
    phase2_by_frame = {round(f): r for f, r in zip(phase2_frames, phase2_reward)}
    merged = {**pre_split_by_frame, **phase2_by_frame}
    return fill_missing_grid_points(merged, f"BOSS seed {seed}")


def build_dico_seed_curve(api, run_name: str):
    """Full curve for one DiCo seed, reindexed onto FRAME_GRID."""
    by_frame = pull_curve_on_grid(api, run_name)
    return fill_missing_grid_points(dict(by_frame), f"DiCo run {run_name}")


def build_extreme_seed0_curve(api, run_name: str):
    """FuPS/NoPS seed-0 curve, from wandb, reindexed onto FRAME_GRID."""
    by_frame = pull_curve_on_grid(api, run_name)
    return fill_missing_grid_points(dict(by_frame), f"extreme seed0 run {run_name}")


def build_extreme_new_seed_curve(name: str, seed: int):
    """FuPS/NoPS new-seed curve, from local JSON, reindexed onto FRAME_GRID."""
    frames, reward = load_full_curve_from_json(BASELINE_EXTREMES_JSON, name, seed)
    by_frame = {round(f): r for f, r in zip(frames, reward)}
    return fill_missing_grid_points(by_frame, f"{name} seed {seed}")


def build_extreme_nov10_seed_curve(name: str, seed: int):
    """FuPS/NoPS 2026-11-10 seed: one list-of-1 JSON per seed, local only."""
    path = RUN_SCRIPTS / "gradps_results" / f"navigation_baseline_{name}_{seed}_20261110.json"
    entry = next(r for r in json.loads(path.read_text()) if r["name"] == name and r["seed"] == seed)
    history = entry["return_history"]
    by_frame = {(i + 1) * FRAMES_PER_ITER: r for i, r in enumerate(history)}
    return fill_missing_grid_points(by_frame, f"{name} seed {seed} (nov10)")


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

    split_curves_raw = np.stack([
        build_split_seed_curve(api, seed, cfg) for seed, cfg in SPLIT_SEEDS.items()
    ])  # (10, N_ITERS)
    dico_curves_raw = np.stack([
        build_dico_seed_curve(api, run_name) for run_name in DICO_SEEDS.values()
    ])  # (10, N_ITERS)
    dico3_curves_raw = np.stack([
        build_dico_seed_curve(api, run_name) for run_name in DICO3_SEEDS.values()
    ])  # (10, N_ITERS)
    fups_curves_raw = np.stack(
        [build_extreme_seed0_curve(api, FUPS_SEED0_RUN)]
        + [build_extreme_new_seed_curve("FuPS", s) for s in FUPS_NEW_SEEDS]
        + [build_extreme_nov10_seed_curve("FuPS", s) for s in EXTREME_NOV10_SEEDS]
    )  # (10, N_ITERS)
    nops_curves_raw = np.stack(
        [build_extreme_seed0_curve(api, NOPS_SEED0_RUN)]
        + [build_extreme_new_seed_curve("NoPS", s) for s in NOPS_NEW_SEEDS]
        + [build_extreme_nov10_seed_curve("NoPS", s) for s in EXTREME_NOV10_SEEDS]
    )  # (10, N_ITERS)

    if export_raw.enabled():
        export_raw.dump("navigation", {
            "BOSS": (list(SPLIT_SEEDS), split_curves_raw),
            "DiCo": (list(DICO_SEEDS), dico_curves_raw),
            "NoPS": ([0] + NOPS_NEW_SEEDS + EXTREME_NOV10_SEEDS, nops_curves_raw),
            "FuPS": ([0] + FUPS_NEW_SEEDS + EXTREME_NOV10_SEEDS, fups_curves_raw),
        }, FRAME_GRID)
        return

    split_final = split_curves_raw[:, -5:].mean(axis=1).mean()
    dico_final = dico_curves_raw[:, -5:].mean(axis=1).mean()
    dico3_final = dico3_curves_raw[:, -5:].mean(axis=1).mean()
    fups_final = fups_curves_raw[:, -5:].mean(axis=1).mean()
    nops_final = nops_curves_raw[:, -5:].mean(axis=1).mean()

    split_curves = np.stack([smooth(c) for c in split_curves_raw])
    dico_curves = np.stack([smooth(c) for c in dico_curves_raw])
    dico3_curves = np.stack([smooth(c) for c in dico3_curves_raw])
    fups_curves = np.stack([smooth(c) for c in fups_curves_raw])
    nops_curves = np.stack([smooth(c) for c in nops_curves_raw])
    split_mean, split_std = split_curves.mean(axis=0), split_curves.std(axis=0)
    dico_mean, dico_std = dico_curves.mean(axis=0), dico_curves.std(axis=0)
    dico3_mean, dico3_std = dico3_curves.mean(axis=0), dico3_curves.std(axis=0)
    fups_mean, fups_std = fups_curves.mean(axis=0), fups_curves.std(axis=0)
    nops_mean, nops_std = nops_curves.mean(axis=0), nops_curves.std(axis=0)

    fig, ax = plt.subplots(figsize=FIGSIZE_IN)

    ax.fill_between(FRAME_GRID, fups_mean - fups_std, fups_mean + fups_std,
                     color=SHARED_COLOR, alpha=0.15, linewidth=0, zorder=1)
    ax.fill_between(FRAME_GRID, nops_mean - nops_std, nops_mean + nops_std,
                     color=NEVER_SHARED_COLOR, alpha=0.15, linewidth=0, zorder=1)
    ax.fill_between(FRAME_GRID, dico_mean - dico_std, dico_mean + dico_std,
                     color=BASELINE_COLOR, alpha=0.12, linewidth=0, zorder=1)
    ax.fill_between(FRAME_GRID, dico3_mean - dico3_std, dico3_mean + dico3_std,
                     color=DICO3_COLOR, alpha=0.12, linewidth=0, zorder=1)
    ax.fill_between(FRAME_GRID, split_mean - split_std, split_mean + split_std,
                     color=SPLIT_COLOR, alpha=0.15, linewidth=0, zorder=1)

    ax.plot(FRAME_GRID, fups_mean, color=SHARED_COLOR, linewidth=1.2,
            linestyle="--", dashes=(4, 2),
            label=f"Full parameter sharing (FuPS, n={len(fups_curves)}) — final {fups_final:.4f}", zorder=2)
    ax.plot(FRAME_GRID, nops_mean, color=NEVER_SHARED_COLOR, linewidth=1.2,
            linestyle="-.",
            label=f"No parameter sharing (NoPS, n={len(nops_curves)}) — final {nops_final:.4f}", zorder=2)
    ax.plot(FRAME_GRID, dico_mean, color=BASELINE_COLOR, linewidth=1.3,
            label=f"DiCo (desired_snd=1.2, n={len(dico_curves)}) — final {dico_final:.4f}", zorder=3)
    ax.plot(FRAME_GRID, dico3_mean, color=DICO3_COLOR, linewidth=1.3,
            label=f"DiCo (desired_snd=3, n={len(dico3_curves)}) — final {dico3_final:.4f}", zorder=3)
    ax.plot(FRAME_GRID, split_mean, color=SPLIT_COLOR, linewidth=1.5,
            label=f"BOSS (switch @ {frame_fmt(SPLIT_FRAME)}, n={len(split_curves)}) — final {split_final:.4f}", zorder=4)
    ax.axvline(SPLIT_FRAME, color=SPLIT_COLOR, linestyle=":", linewidth=0.9, alpha=0.6, zorder=2)

    ax.set_xlim(0, HORIZON_FRAMES)
    # Lower bound below 0, not clamped to it: every curve here dips genuinely negative
    # for the first few iterations (before any policy learns anything useful) --
    # clipping at 0 flattened that real dip against the axis, making the line look
    # artificially "broken" where it then peels off and rises.
    ax.set_ylim(-0.026, 0.036)  # legend sits below the axes, no headroom needed
    ax.set_xlabel("Training frames")
    ax.set_ylabel("Reward per agent, per step")
    ax.set_title(
        "Navigation/IPPO: FuPS vs. NoPS vs. BOSS vs. DiCo (1.2, 3)",
        loc="left", pad=6,
    )
    style_axis(ax)
    legend = ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2,
        frameon=False, handlelength=1.6, handletextpad=0.5, columnspacing=1.5,
        labelspacing=0.5,
    )
    legend.get_frame().set_linewidth(0.6)

    fig.tight_layout()
    fig.savefig(GRAPH_DIR / "navigation_shared_split_dico.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(GRAPH_DIR / "navigation_shared_split_dico.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    for name, arr in (("FuPS", fups_curves_raw), ("NoPS", nops_curves_raw),
                      ("BOSS", split_curves_raw), ("DiCo", dico_curves_raw), ("DiCo3", dico3_curves_raw)):
        f5 = arr[:, -5:].mean(axis=1)
        print(f"{name}: n={len(f5)} mean={f5.mean():.4f} sd={f5.std(ddof=1):.4f} seeds={np.round(f5, 4).tolist()}")
    print(f"Saved figure to {GRAPH_DIR / 'navigation_shared_split_dico.pdf'} and .png")


if __name__ == "__main__":
    main()
