"""Dispersion/MADDPG: shared vs. never-shared vs. BO-optimal split vs. DiCo, per-agent
reward. Same comparison as plot_navigation_shared_split_dico.py, for the dispersion task.

Unlike navigation, wandb was ON for every run used here (the user's own note: "for
dispersion I turned on wandb"), so all three baseline/DiCo curves come straight from the
wandb project `heihu999-individual/benchmarl` via the API -- no local JSON/log-scraping
needed for those three. This also sidesteps the episode-length normalization gotcha
documented in plot_dispersion_bo_switch_curve.py's docstring (that script had to divide
the DiCo baseline's per-episode `agents_return` by each eval step's own actual
`episode_len_mean`, scraped from a local wandb binary, to get a comparable per-step
number) -- wandb already logs `collection/agents/reward/reward_mean` as the raw
per-iteration, per-agent value directly, and its final value here (0.0376) lands right
next to that script's manually-corrected DiCo estimate (~0.0369), confirming the two
approaches agree.

The one piece NOT in wandb: the switch-point Bayesian-optimization campaign itself
(bo_split_point_dispersion.py) ran with wandb OFF (see session-workflow-prefs memory
note), so the seed-0 BO-optimal split curve's phase-2 segment still has to come from the
campaign's local results file. The two later seed reruns of that same switch point DID
run with wandb on (run_scripts/dispersion_seed_rerun_2586000_20260924.log), so their
phase-2 segments come from wandb like everything else; only their phase-2
`return_history` also lives in the local seed-rerun JSON, used as a cross-check.

**2026-09-25 update -- mean +/- std bands added for the two multi-seed approaches.**
Split-optimal (switch @ 2,586,000) and DiCo (desired_snd=6) each now have 2-3 seeds
(see dispersion-seed-reruns memory note); shared/never-shared remain single-seed
(never re-run at another seed) so they stay plotted as plain lines. All curves for a
given approach share the same iteration grid (FRAMES_PER_ITER=6,000, 2040 iterations
total for every run here), so the mean/std at each of those 2040 points is a plain
elementwise stat across the seed curves -- no interpolation needed.

Runs/data used (confirmed via each run's wandb config):
  - Shared (all the time), seed 0 only: wandb run
    `maddpg_dispersion_mlp__0653a4b2_26_09_17-22_37_07`, share_policy_params=True for
    the full 0->12,240,000-frame run. Final reward_mean 0.0106 -- see
    dispersion-baseline-extremes memory note.
  - Not shared (never), seed 0 only: wandb run
    `maddpg_dispersion_mlp__634d89ca_26_09_18-02_14_53`, share_policy_params=False from
    frame 0, full 12,240,000-frame run. Final 0.0291.
  - BO-optimal split (switch @ 2,586,000), 3 seeds:
      seed 0: pre-split segment spliced from the "shared" run above (both seed 0,
        share_policy_params=True during 0->2,586,000, so this is the actual
        deterministic trajectory); phase-2 segment from
        run_scripts/gradps_results/dispersion_bo_results_20260915.json, entry
        switch_frame=2586000 (final_return=0.0430; the best of the 8-point BO
        campaign, see dispersion-phase1-caching memory note).
      seed 1358244718: pre-split from wandb run
        `maddpg_dispersion_mlp__d3db17e3_26_09_24-18_21_42` (this seed's own phase-1
        run, NOT reusing seed 0's shared curve); phase-2 from wandb run
        `dispersion_seed_rerun_2586000_run1358244718_split`. final_return=0.0399.
      seed 2079420767: pre-split from wandb run
        `maddpg_dispersion_mlp__4df8e737_26_09_24-22_45_52`; phase-2 from wandb run
        `dispersion_seed_rerun_2586000_run2079420767_split`. final_return=0.0428.
  - DiCo (desired_snd=6), 3 seeds:
      seed 0: wandb run
        `maddpg_dispersion_hetcontrolmlpempirical__cc877eaf_26_09_16-19_51_27`, full
        12,240,000-frame run. Final 0.0376.
      seed 742700491: wandb run
        `maddpg_dispersion_hetcontrolmlpempirical__cfed6187_26_09_24-22_50_01`, full
        12,240,000-frame run. Final 0.0275.
      seed 1899728143: crashed mid-run (transient NFS write error), then hit a real
        checkpoint-restore bug on the first resume attempt (root-caused, patched --
        see dispersion-seed-reruns memory note) before finally completing on the third
        attempt, 2026-09-26. Final return ~0.0365. Its wandb history is unusable past
        the original crash point (only 940 of 2040 points survived -- same wandb
        step-collision bug documented for navigation), so this curve is reconstructed
        from the raw console logs instead -- see
        `build_dico_seed_1899728143_curve()`'s docstring for the splice-point
        reasoning (iteration 816, not the crash point).

**2026-11-11 update -- 6639862 `disp10` array seeds added.** Slurm array 6639862
(2026-11-10) ran 5 new seeds each of FuPS (tasks 6-10) and NoPS (tasks 11-15) and 6 new
seeds of BOSS@2.586M (tasks 0-5); its DiCo tasks (16-21) hit the 16h limit unfinished
and are NOT used. Those curves come from the per-task console logs
(`run_scripts/dispersion_disp10_6639862_<task>_20261110.log`), keyed by the tqdm
`N/2040` iteration counter (continuous across BOSS's two phases; keying by N also drops
tqdm's duplicated 100% line). FuPS/NoPS are therefore now multi-seed (seed 0 from wandb +
5 log seeds = 6) and drawn as mean +/- std bands like BOSS (3 old + 6 new = 9) and DiCo
(unchanged, 3).

**2026-11-12 update -- 6897877 `disp_fn` array seeds added.** Slurm array 6897877
(2026-11-11 evening; tasks 0-3 FuPS, 4-7 NoPS, same 4 seeds in both arms) finished after
the 11-11 figure was drawn. Its 8 console logs are all clean 1..2040 (the `exit=1` lines
at the end of 7 of them are a post-training `[VGL] Invalid EGL device` video-render
error, not a training failure). FuPS/NoPS go from n=6 to n=10 (seed 0 from wandb + 5
disp10 + 4 disp_fn). NOTE: the earlier 2026-11-10 `disp_fn` array 6575646 (seeds
330559331, 26138758, 1252953685, 1055975588) also completed cleanly but is NOT plotted --
the 11-11 sbatch comment targets "10 seeds" which this already reaches; see
DISP_FN_OLD_JOB below if it should be added.

**2026-11-15 update -- DiCo is now 10 COMPLETE seeds, x-axis extended to the full 12.24M.**
The 6 incomplete disp10 DiCo seeds (tasks 16-21, timed out at 1438-1690/2040) are replaced
by the 6 complete relaunch runs in `DICO6_LOGS` (same seeds: 831306224, 697187944,
1240794067, 177451775, 847823021, 2005704770; Slurm 7205569 + 7205539, 2040/2040, parsed
from console logs). DiCo = 4 earlier complete seeds + these 6. The truncated "9-seed
partial" curve is gone, so XMAX goes 8M -> 12.24M and the legend values are now the
last-5 mean at the end of every run.

Output: dispersion_shared_split_dico_10seed.pdf / .png in this directory.
"""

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
SHARED_RUN = "maddpg_dispersion_mlp__0653a4b2_26_09_17-22_37_07"
NEVER_SHARED_RUN = "maddpg_dispersion_mlp__634d89ca_26_09_18-02_14_53"

# BO-optimal split @ 2,586,000: one (pre_split_run, phase2_source) pair per seed.
# phase2_source is either a wandb run name (str) or ("json", path, switch_frame) for
# the original seed-0 campaign entry, which has no phase-2 wandb log.
SPLIT_FRAME = 2_586_000
# 2026-11-11: BOSS seeds dropped from the figure at the user's request.
BOSS_EXCLUDE = {0, 2005704770}  # 2026-11-15: 177451775 added back, 2005704770 dropped (user request)
# 2026-11-11: three earlier BOSS@2.586M seeds (9-10 Nov), curves parsed from their console
# logs (same tqdm format as the disp10 BOSS logs; no method/seed header line).
BOSS_EXTRA_LOGS = {
    1739565901: "dispersion_boss_seed1739565901_20261109.log",
    551187437: "dispersion_boss_6564974_0_20261110.log",
    1946013838: "dispersion_boss_6567921_seed1946013838_20261110.log",
}
SPLIT_SEEDS = {
    0: {
        "pre_split_run": SHARED_RUN,
        "phase2_json": RUN_SCRIPTS / "gradps_results" / "dispersion_bo_results_20260915.json",
    },
    1358244718: {
        "pre_split_run": "maddpg_dispersion_mlp__d3db17e3_26_09_24-18_21_42",
        "phase2_run": "dispersion_seed_rerun_2586000_run1358244718_split",
    },
    2079420767: {
        "pre_split_run": "maddpg_dispersion_mlp__4df8e737_26_09_24-22_45_52",
        "phase2_run": "dispersion_seed_rerun_2586000_run2079420767_split",
    },
}

# DiCo (desired_snd=6): one wandb run per seed, full 12,240,000-frame trajectory.
DICO_SEEDS = {
    0: "maddpg_dispersion_hetcontrolmlpempirical__cc877eaf_26_09_16-19_51_27",
    742700491: "maddpg_dispersion_hetcontrolmlpempirical__cfed6187_26_09_24-22_50_01",
}

# Seed 1899728143's wandb history is unusable (see build_dico_seed_1899728143_curve's
# docstring) -- reconstructed from the raw console logs instead, spliced at iteration
# 816 (the last checkpoint that survived, used to restore -- see dispersion-seed-reruns
# memory note for the crash/patch/resume story).
DICO_SEED_1899728143_ORIGINAL_LOG = RUN_SCRIPTS / "dico_dispersion_snd6_seed1899728143_20260924.log"
DICO_SEED_1899728143_RESUME_LOG = RUN_SCRIPTS / "dico_dispersion_snd6_seed1899728143_resume3_20260925.log"
DICO_SEED_1899728143_SPLICE_ITER = 816

# 2026-11-10 Slurm array 6639862 ("disp10"): task id -> (method, seed). Curves are parsed
# from the console logs; see module docstring.
DISP10_JOB = "6639862"
DISP10_TASKS = {
    "BOSS": {0: 831306224, 1: 697187944, 2: 1240794067, 3: 177451775, 4: 847823021, 5: 2005704770},
    "FuPS": {6: 831306224, 7: 697187944, 8: 1240794067, 9: 177451775, 10: 847823021},
    "DiCo": {16: 831306224, 17: 697187944, 18: 1240794067, 19: 177451775, 20: 847823021, 21: 2005704770},
    "NoPS": {11: 831306224, 12: 697187944, 13: 1240794067, 14: 177451775, 15: 847823021},
}

# 2026-11-14/15 relaunch of the 6 DiCo seeds that timed out in disp10 (tasks 16-21), all
# complete 2040/2040: seed -> console log. idx 3,4 ran on V100 (job 7205539), the rest in 7205569.
DICO6_LOGS = {
    831306224: "dispersion_dico6_7205569_0_20261114.log",
    697187944: "dispersion_dico6_7205569_1_20261114.log",
    1240794067: "dispersion_dico6_7205569_2_20261114.log",
    177451775: "dispersion_dico6v_7205539_3_20261114.log",
    847823021: "dispersion_dico6v_7205539_4_20261114.log",
    2005704770: "dispersion_dico6_7205569_5_20261114.log",
}

# 2026-11-12 Slurm array 6897877 ("disp_fn", launched 2026-11-11): task -> (method, seed).
DISP_FN_JOB = "6897877"
DISP_FN_TASKS = {
    "FuPS": {0: 567200918, 1: 1614105764, 2: 707832491, 3: 1199674213},
    "NoPS": {4: 567200918, 5: 1614105764, 6: 707832491, 7: 1199674213},
}
# Not plotted (see docstring): 11-10 array 6575646, same layout, seeds
# 330559331, 26138758, 1252953685, 1055975588.
DISP_FN_OLD_JOB = "6575646"

FRAMES_PER_ITER = 6_000
XMAX = 12_240_000  # x-axis limit (2026-11-15: cropped from the 12.24M full budget); legend values are evaluated here
N_ITERS = 2040
FRAME_GRID = [(i + 1) * FRAMES_PER_ITER for i in range(N_ITERS)]

REWARD_KEY = "collection/agents/reward/reward_mean"
FRAMES_KEY = "counters/total_frames"

SHARED_COLOR = "#898781"
NEVER_SHARED_COLOR = "#eb6834"
SPLIT_COLOR = "#2a78d6"
BASELINE_COLOR = "#0b0b0b"
GRID_COLOR = "#e1e0d9"
TEXT_COLOR = "#0b0b0b"

FIGSIZE_IN = (5.5, 3.1)  # taller than the other plot_*.py scripts' 2.6in -- the legend
# now carries each curve's final value, which needs the extra vertical room to sit
# clear of the curves instead of overlapping them.
# in this directory, so on-page font size matches when placed at \includegraphics[width=
# \linewidth].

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
    "pdf.fonttype": 42,  # embed as real (editable, searchable) fonts, not Type 3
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
    """Same as pull_curve, but reindexed onto FRAME_GRID (dict lookup keyed by the
    rounded frame count) so curves from different runs can be stacked elementwise
    without interpolation. Raises if a run is missing a grid point outright."""
    frames, reward = pull_curve(api, run_name)
    by_frame = {round(f): r for f, r in zip(frames, reward)}
    return by_frame


def fill_missing_grid_points(merged: dict, label: str, max_missing_frac=0.01):
    """Linearly interpolate any FRAME_GRID point wandb's scan_history dropped (seen:
    a handful of dropped/duplicated steps per run, wandb-side, unrelated to training --
    never more than a couple of points out of 2040). Raises if more than
    max_missing_frac of the grid is missing, since that would mean something is
    actually wrong rather than a logging blip."""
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


def load_bo_optimal_split_seed0_phase2():
    """(frames, reward) for the seed-0 BO campaign's phase-2-only history -- local JSON
    only, since wandb was off for that sweep."""
    results = json.loads(SPLIT_SEEDS[0]["phase2_json"].read_text())
    entry = next(r for r in results if r["switch_frame"] == SPLIT_FRAME)
    history = entry["return_history"]
    frames = [SPLIT_FRAME + (i + 1) * FRAMES_PER_ITER for i in range(len(history))]
    return frames, history


def build_split_seed_curve(api, seed: int, cfg: dict):
    """Full 0->12,240,000-frame curve for one BO-optimal-split seed, reindexed onto
    FRAME_GRID: pre-split segment from that seed's own phase-1 run, phase-2 segment
    from wandb (or, for seed 0 only, the campaign's local JSON)."""
    pre_split_by_frame = pull_curve_on_grid(api, cfg["pre_split_run"])
    if "phase2_json" in cfg:
        phase2_frames, phase2_reward = load_bo_optimal_split_seed0_phase2()
        phase2_by_frame = {round(f): r for f, r in zip(phase2_frames, phase2_reward)}
    else:
        phase2_by_frame = pull_curve_on_grid(api, cfg["phase2_run"])
    merged = {**pre_split_by_frame, **phase2_by_frame}
    return fill_missing_grid_points(merged, f"split seed {seed}")


def build_dico_seed_curve(api, run_name: str):
    """Full curve for one DiCo seed, reindexed onto FRAME_GRID."""
    by_frame = pull_curve_on_grid(api, run_name)
    return fill_missing_grid_points(dict(by_frame), f"DiCo run {run_name}")


def build_disp10_curve(task_id: int, method: str, seed: int, partial: bool = False) -> np.ndarray:
    """Full 2040-iteration curve for one 6639862 array task, from its console log.
    Keyed by the tqdm iteration counter N (last write per N wins; BOSS has a phase-1 bar
    over 1..431 and a phase-2 bar over 432..2040, both counting global iterations), so
    tqdm's repeated 100% line doesn't create duplicates. Verifies the
    log header's method/seed and that all 2040 iterations are present."""
    path = RUN_SCRIPTS / f"dispersion_disp10_{DISP10_JOB}_{task_id}_20261110.log"
    text = path.read_text(errors="replace").replace("\r", "\n")
    header = re.match(r"host=\S+ method=(\w+) seed=(\d+)", text)
    if not header or header.group(1) != method or int(header.group(2)) != seed:
        raise RuntimeError(f"{path.name}: header {header and header.groups()} != ({method}, {seed})")
    by_iter = {}
    for m in re.finditer(r"mean return = (-?[0-9.]+):\s+\d+%\|[^|]*\| (\d+)/\d+", text):
        by_iter[int(m.group(2))] = float(m.group(1))
    n = max(by_iter) if partial else N_ITERS
    if sorted(by_iter) != list(range(1, n + 1)) or (not partial and n != N_ITERS):
        raise RuntimeError(f"{path.name}: got {len(by_iter)} iterations, not a clean 1..{n}")
    return np.array([by_iter[i] for i in range(1, n + 1)])


def build_disp_fn_curve(task_id: int, method: str, seed: int) -> np.ndarray:
    """Full 2040-iteration curve for one 6897877 `disp_fn` array task, from its console
    log. Header format differs from disp10's: `host=.. arm=<FuPS|NoPS> share_policy_params=..
    seed=N job=..`. Same clean-1..2040 requirement."""
    path = RUN_SCRIPTS / f"dispersion_disp_fn_{DISP_FN_JOB}_{task_id}_20261111.log"
    text = path.read_text(errors="replace").replace("\r", "\n")
    header = re.match(r"host=\S+ arm=(\w+) share_policy_params=\w+ seed=(\d+)", text)
    if not header or header.group(1) != method or int(header.group(2)) != seed:
        raise RuntimeError(f"{path.name}: header {header and header.groups()} != ({method}, {seed})")
    by_iter = {int(m.group(2)): float(m.group(1)) for m in re.finditer(
        r"mean return = (-?[0-9.]+):\s+\d+%\|[^|]*\| (\d+)/\d+", text)}
    if sorted(by_iter) != list(range(1, N_ITERS + 1)):
        raise RuntimeError(f"{path.name}: got {len(by_iter)} iterations, not a clean 1..{N_ITERS}")
    return np.array([by_iter[i] for i in range(1, N_ITERS + 1)])


def build_log_curve(log_name: str, seed: int) -> np.ndarray:
    """Full 2040-iteration curve from one console log (clean 1..2040 required); checks
    that the log names this seed somewhere in its header."""
    path = RUN_SCRIPTS / log_name
    text = path.read_text(errors="replace").replace("\r", "\n")
    if not re.search(rf"seed[=:]\s*{seed}\b", text):
        raise RuntimeError(f"{path.name}: seed {seed} not found in header")
    by_iter = {int(m.group(2)): float(m.group(1)) for m in re.finditer(
        r"mean return = (-?[0-9.]+):\s+\d+%\|[^|]*\| (\d+)/\d+", text)}
    if sorted(by_iter) != list(range(1, N_ITERS + 1)):
        raise RuntimeError(f"{path.name}: got {len(by_iter)} iterations, not a clean 1..{N_ITERS}")
    return np.array([by_iter[i] for i in range(1, N_ITERS + 1)])


def _parse_mean_returns(log_path: Path) -> list:
    """Every `mean return = X` value printed to this console log, in print order
    (one per completed iteration -- tqdm's progress-bar postfix)."""
    text = log_path.read_text(errors="replace")
    return [float(x) for x in re.findall(r"mean return = ([0-9.]+)", text)]


def build_dico_seed_1899728143_curve() -> np.ndarray:
    """Full 2040-iteration curve for DiCo seed 1899728143, stitched from two console
    logs -- this run's wandb history is unusable (only 940 of 2040 points survived:
    the crash-and-resume hit the same wandb step-collision bug as navigation's
    [[navigation-seed-reruns]], so every post-resume log call landed on a step wandb
    had already passed and got silently dropped).

    Splice point is iteration 816, NOT the crash point (iteration ~937/939) -- 816 is
    where the last checkpoint that actually got restored from was saved. The original
    process kept training live past that checkpoint, to iteration ~937, before
    crashing; but restoring from checkpoint_816 rolled the model/optimizer/buffer
    state back to iteration 816 and re-simulated forward under a re-seeded RNG
    (`seed_everything()` runs again on restore -- see CLAUDE.md's framework facts and
    the navigation-seed-reruns precedent for the same effect). So the original run's
    own iterations 817-937 never persisted into the final trained model and are
    discarded here; iterations 817-2040 come from the successful resume instead, which
    is what actually shaped the model going forward from the iter-816 checkpoint.
    """
    original = _parse_mean_returns(DICO_SEED_1899728143_ORIGINAL_LOG)
    resume = _parse_mean_returns(DICO_SEED_1899728143_RESUME_LOG)
    pre_splice = original[:DICO_SEED_1899728143_SPLICE_ITER]  # iterations 1-816
    post_splice = resume[: N_ITERS - DICO_SEED_1899728143_SPLICE_ITER]  # iterations 817-2040
    stitched = pre_splice + post_splice
    if len(stitched) != N_ITERS:
        raise RuntimeError(f"seed 1899728143: stitched length {len(stitched)} != {N_ITERS}")
    return np.array(stitched)


EMA_ALPHA = 0.9  # y_t = alpha * y_{t-1} + (1 - alpha) * x_t


def smooth(y: np.ndarray, alpha: float = EMA_ALPHA) -> np.ndarray:
    """Causal exponential moving average: y_t = alpha*y_{t-1} + (1-alpha)*x_t, y_0 = x_0.
    Unlike a centered window, this only ever looks backward, so it can't bleed a
    later value (e.g. the post-split jump) into earlier points. Raw per-iteration
    `reward_mean` is extremely noisy (single-transition-batch estimate); smoothing is
    purely cosmetic -- the printed final stats below use the true unsmoothed
    last-5-iteration values, not this."""
    out = np.empty_like(y, dtype=float)
    out[0] = y[0]
    for i in range(1, len(y)):
        out[i] = alpha * out[i - 1] + (1 - alpha) * y[i]
    return out


def main():
    api = wandb.Api()

    # FuPS / NoPS: seed 0 from wandb (on the grid) + 5 disp10 + 4 disp_fn log seeds each.
    shared_curves_raw = np.stack([
        fill_missing_grid_points(dict(pull_curve_on_grid(api, SHARED_RUN)), "FuPS seed 0"),
    ] + [build_disp10_curve(t, "FuPS", sd) for t, sd in DISP10_TASKS["FuPS"].items()]
      + [build_disp_fn_curve(t, "FuPS", sd) for t, sd in DISP_FN_TASKS["FuPS"].items()])
    never_curves_raw = np.stack([
        fill_missing_grid_points(dict(pull_curve_on_grid(api, NEVER_SHARED_RUN)), "NoPS seed 0"),
    ] + [build_disp10_curve(t, "NoPS", sd) for t, sd in DISP10_TASKS["NoPS"].items()]
      + [build_disp_fn_curve(t, "NoPS", sd) for t, sd in DISP_FN_TASKS["NoPS"].items()])

    # Raw (unsmoothed) per-seed curves, fetched once. "Final" stats below are the
    # mean of each seed's own last 5 raw iterations -- matching the numbers quoted
    # elsewhere in this project's notes/memory -- computed from these before smoothing.
    split_curves_raw = np.stack([
        build_split_seed_curve(api, seed, cfg) for seed, cfg in SPLIT_SEEDS.items()
        if seed not in BOSS_EXCLUDE
    ] + [build_disp10_curve(t, "BOSS", sd) for t, sd in DISP10_TASKS["BOSS"].items()
         if sd not in BOSS_EXCLUDE]
      + [build_log_curve(name, sd) for sd, name in BOSS_EXTRA_LOGS.items()
         if sd not in BOSS_EXCLUDE]
    )  # (n_split_seeds, N_ITERS)
    boss_seed_ids = ([sd for sd in SPLIT_SEEDS if sd not in BOSS_EXCLUDE]
                     + [sd for sd in DISP10_TASKS["BOSS"].values() if sd not in BOSS_EXCLUDE]
                     + [sd for sd in BOSS_EXTRA_LOGS if sd not in BOSS_EXCLUDE])
    nops_seed_ids = [0] + list(DISP10_TASKS["NoPS"].values()) + list(DISP_FN_TASKS["NoPS"].values())
    assert len(nops_seed_ids) == len(never_curves_raw)
    dico_seed_ids = list(DICO_SEEDS) + [1899728143, 1800812433] + list(DICO6_LOGS)
    dico_curves_raw = np.stack([
        build_dico_seed_curve(api, run_name) for run_name in DICO_SEEDS.values()
    ] + [build_dico_seed_1899728143_curve(),
         # 2026-11-11: complete DiCo run from the 9 Nov 4-seed queue, parsed from its log.
         build_log_curve("dico_dispersion_snd6_seed1800812433_20261109.log", 1800812433),
         ] + [build_log_curve(log, sd) for sd, log in DICO6_LOGS.items()
         ])  # (10, N_ITERS): 4 earlier + 6 from the 2026-11-14 relaunch, all complete

    # Legend values are taken at the plotted x-limit (x-limit 12.3M is past the data; legend capped at the last iteration, 12.24M): mean of
    # each seed's raw iterations K-4..K, K = XMAX // FRAMES_PER_ITER = 2040.
    K = min(XMAX // FRAMES_PER_ITER, N_ITERS)  # capped: data ends at 12.24M
    assert K <= N_ITERS
    split_seed_finals = split_curves_raw[:, K - 5:K].mean(axis=1)
    dico_seed_finals = dico_curves_raw[:, K - 5:K].mean(axis=1)
    split_final = split_seed_finals.mean()
    shared_final = shared_curves_raw[:, K - 5:K].mean()
    never_final = never_curves_raw[:, K - 5:K].mean()
    dico_final = dico_seed_finals.mean()

    # Smoothed per seed, then averaged -- raw per-iteration reward_mean is noisy
    # enough (single-transition-batch estimate) that averaging alone still leaves a
    # jagged mean/std band; smoothing each seed first before aggregating is what
    # actually cleans up the plotted curve.
    split_curves = np.stack([smooth(c) for c in split_curves_raw])
    dico_curves = np.stack([smooth(c) for c in dico_curves_raw])
    split_mean, split_std = split_curves.mean(axis=0), split_curves.std(axis=0)
    dico_mean, dico_std = dico_curves.mean(axis=0), dico_curves.std(axis=0)  # 10 complete seeds
    if export_raw.enabled():
        export_raw.dump("dispersion", {
            "BOSS": (boss_seed_ids, split_curves_raw),
            "DiCo": (dico_seed_ids, dico_curves_raw),
            "NoPS": (nops_seed_ids, never_curves_raw),
            "FuPS": ([0] + list(DISP10_TASKS["FuPS"].values()) + list(DISP_FN_TASKS["FuPS"].values()), shared_curves_raw),
        }, FRAME_GRID)
        return

    shared_curves = np.stack([smooth(c) for c in shared_curves_raw])
    never_curves = np.stack([smooth(c) for c in never_curves_raw])
    shared_mean, shared_std = shared_curves.mean(axis=0), shared_curves.std(axis=0)
    never_mean, never_std = never_curves.mean(axis=0), never_curves.std(axis=0)

    # Per-seed value = mean of that seed's last 5 raw iterations (same as the legend numbers).
    boss_vals = split_curves_raw[:, -5:].mean(axis=1)
    dico_vals = dico_curves_raw[:, -5:].mean(axis=1)
    nops_vals = never_curves_raw[:, -5:].mean(axis=1)
    with open(GRAPH_DIR / "dispersion_boss_dico_seed_values.csv", "w") as fh:
        fh.write("method,seed,final_last5_mean\n")
        for m, ids, vals in (("BOSS", boss_seed_ids, boss_vals), ("DiCo", dico_seed_ids, dico_vals),
                           ("NoPS", nops_seed_ids, nops_vals)):
            for sd, v in zip(ids, vals):
                fh.write(f"{m},{sd},{v:.4f}\n")
    for m, ids, vals in (("BOSS", boss_seed_ids, boss_vals), ("DiCo", dico_seed_ids, dico_vals),
                       ("NoPS", nops_seed_ids, nops_vals)):
        print(m, "per-seed final:", {sd: round(float(v), 4) for sd, v in zip(ids, vals)})

    fig, ax = plt.subplots(figsize=FIGSIZE_IN)
    # 2026-11-15: per-seed faint lines removed at user's request (mean +/- std bands only)

    ax.fill_between(FRAME_GRID, dico_mean - dico_std, dico_mean + dico_std,
                     color=BASELINE_COLOR, alpha=0.12, linewidth=0, zorder=1)
    ax.fill_between(FRAME_GRID, split_mean - split_std, split_mean + split_std,
                     color=SPLIT_COLOR, alpha=0.15, linewidth=0, zorder=1)

    ax.fill_between(FRAME_GRID, shared_mean - shared_std, shared_mean + shared_std,
                     color=SHARED_COLOR, alpha=0.18, linewidth=0, zorder=1)
    ax.fill_between(FRAME_GRID, never_mean - never_std, never_mean + never_std,
                     color=NEVER_SHARED_COLOR, alpha=0.15, linewidth=0, zorder=1)
    ax.plot(FRAME_GRID, shared_mean, color=SHARED_COLOR, linewidth=1.2,
            linestyle="--", dashes=(4, 2),
            label=f"Full parameter sharing (FuPS, n={len(shared_curves)}) — {shared_final:.4f}", zorder=2)
    ax.plot(FRAME_GRID, never_mean, color=NEVER_SHARED_COLOR, linewidth=1.2,
            linestyle="-.",
            label=f"No parameter sharing (NoPS, n={len(never_curves)}) — {never_final:.4f}", zorder=2)
    ax.plot(FRAME_GRID, dico_mean, color=BASELINE_COLOR, linewidth=1.3,
            label=(f"DiCo (desired_snd=6, n={len(dico_curves)}) — "
                   f"{dico_final:.4f}"), zorder=3)

    ax.plot(FRAME_GRID, split_mean, color=SPLIT_COLOR, linewidth=1.5,
            label=(f"BOSS (switch @ {frame_fmt(SPLIT_FRAME)}, n={len(split_curves)}) — "
                   f"{split_final:.4f}"), zorder=4)
    ax.axvline(SPLIT_FRAME, color=SPLIT_COLOR, linestyle=":", linewidth=0.9, alpha=0.6, zorder=2)

    ax.set_xlim(0, XMAX)
    ax.set_ylim(0, None)
    ax.set_xlabel("Training frames")
    ax.set_ylabel("Reward per agent, per step")
    ax.set_title(
        "Dispersion/MADDPG: FuPS vs. NoPS vs. BOSS vs. DiCo",
        loc="left", pad=6,
    )
    style_axis(ax)
    legend = ax.legend(
        title=f"Reward at {K * FRAMES_PER_ITER / 1e6:.2f}M frames", title_fontsize=7, alignment="left",
        loc="upper left", frameon=True, framealpha=0.9, edgecolor=GRID_COLOR,
        fancybox=False, handlelength=1.6, handletextpad=0.5, borderaxespad=0.4,
        labelspacing=0.5,
    )
    legend.get_frame().set_linewidth(0.6)

    fig.tight_layout()
    fig.savefig(GRAPH_DIR / "dispersion_shared_split_dico_10seed.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(GRAPH_DIR / "dispersion_shared_split_dico_10seed.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    for name, fin in (("FuPS", shared_curves_raw), ("NoPS", never_curves_raw),
                      ("BOSS", split_curves_raw), ("DiCo", dico_curves_raw)):
        f5 = fin[:, -5:].mean(axis=1)
        print(f"{name}: n={len(f5)} mean={f5.mean():.4f} sd={f5.std(ddof=1):.4f} seeds={np.round(f5, 4).tolist()}")
    print(f"Saved figure to {GRAPH_DIR / 'dispersion_shared_split_dico_10seed.pdf'} and .png")


if __name__ == "__main__":
    main()
