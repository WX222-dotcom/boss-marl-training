"""Plot the full reward-vs-frames training curve for one switch point evaluated by the
dispersion/MADDPG shared/split Bayesian-optimization campaign, in the same ICLR paper
style as the other plot_*.py scripts in this directory.

This is a different question from plot_dispersion_bo_results.py-style summary/small-
multiples figures (final return vs. switch point across a campaign): this script is the
single-run diagnostic -- one evaluation's whole training trajectory, shared phase 1
through phase 2, with the switch point marked. Default target is SWITCH_FRAME=2,586,000,
the best-performing point in the campaign as of 2026-09-17 (final_return=0.0430, mean of
the last 5 iterations) -- see dispersion_phase1_caching memory note / CLAUDE.md's
"Current work: shared-then-split policy parameters" section for the campaign writeup.

Data, two different provenances stitched into one curve:
  - Phase 2 (post-split): run_scripts/gradps_results/dispersion_bo_results_20260915.json,
    the `return_history` field for the matching switch_frame entry. This is an EXACT
    reconstruction, not an approximation: return_history is logged once per phase-2
    training iteration starting immediately after the restore, and the entry's own
    switch_frame plus FRAMES_PER_ITER give every point's frame count with no ambiguity
    (contrast plot_navigation_bo_results.py's reconstruct_frames(), which has to
    approximate because that script's source data doesn't carry an explicit switch_frame
    per history the same way).
  - Phase 1 (shared): NOT stored anywhere in the results JSON -- the BO campaign script
    (run_scripts/bo_split_point_dispersion.py) only starts recording return_history after
    the split. This script recovers it by scraping the campaign's raw stdout log
    (run_scripts/dispersion_bo_20260915.log) for the "mean return = ..." progress-bar
    lines phase 1 prints every iteration. Phase-1 checkpoint caching (see
    bo_split_point_dispersion.py's run_phase1() docstring) means a given switch point's
    phase 1 is usually SPLIT ACROSS MULTIPLE run blocks in the log: each run resumes from
    the nearest smaller cached switch point instead of retraining from frame 0, so e.g.
    the 2,586,000 curve here is stitched from run 0 (0->600K, trained from scratch), run 3
    (600K->1.134M, cache hit resuming from run 0's checkpoint), and run 4 (1.134M->2.586M,
    cache hit resuming from run 3's checkpoint) -- three separate blocks in the log,
    chained automatically below by following each run's "resuming from N frames" line
    back to base_frame=0, rather than hardcoding which run indices apply. Every run in one
    campaign shares the same seed, so this stitched curve is the actual deterministic
    training trajectory, not an interpolation.

Caveat: the phase-1 log-scraping is tied to dispersion_bo_20260915.log's exact text
format (tqdm progress bars redirected to a file, so each iteration's update is a
separate "mean return = ...: NN%|...| iter/total [...]" fragment rather than a clean
record) -- if the campaign script's print format ever changes, or this is pointed at a
different campaign's log, re-check PHASE1_PATTERN and RUN_HEADER_PATTERN still match.

Curves are raw per-iteration values, unsmoothed -- same convention as
plot_dispersion_results.py and plot_navigation_bo_results.py's small multiples.

Also overlays the DiCo baseline (MADDPG + HetControlMlpEmpirical, desired_snd=6), the
run the user launched themselves 2026-09-16 19:51 (outputs/2026-09-16/19-51-27/..., see
project_dispersion_dico_baseline memory note), which finished cleanly to the full
12,240,000-frame budget overnight -- black solid line, same role as in
plot_dispersion_results.py.

Metric alignment for the overlay: the JSON log's `agents_return` is a per-EPISODE
accumulated return (200-episode eval sampled every 120,000 frames / 20 iterations), not
directly comparable to the BO campaign's `return_history`, which is the raw
per-ITERATION training reward (`Experiment.mean_return`, one 6,000-frame collection
window). Converting requires dividing by the episode length -- but NOT a fixed
max_steps=100: dispersion's `done()` (vmas/scenarios/dispersion.py) terminates the
episode early once every landmark has been claimed, and the reward itself is a SPARSE
one-time credit per landmark (reciprocal of how-many-agents-on-it at the moment it's
first reached, see dispersion.py's reward()), not a dense per-step signal -- so episode
length shrinks a lot as the policy improves (measured for this exact run via its wandb
`eval/reward/episode_len_mean`: ~99-100 steps early in training, down to ~27 steps by
12.24M frames). Dividing final `agents_return` (~0.995) by a fixed 100 badly
underestimates the true per-step rate (0.00995 vs. the correct ~0.0369, a ~3.7x error
purely from the wrong divisor) -- caught and fixed 2026-09-17 after a first pass used
the fixed-100 version, which looked plausible but was wrong. The correct per-step value
divides each eval step's `agents_return` by THAT step's own `episode_len_mean`, pulled
from the run's local wandb binary log (same technique as plot_dispersion_results.py's
`_read_episode_len`, reused here) and aligned on `counters/total_frames`, which matches
the JSON log's `step_count` exactly (both are the same 102 eval checkpoints).

Both curves are now the individual-reward per-agent-per-step definition (see the
dispersion_share_rew_bug memory note: share_rew is silently ignored upstream, so every
dispersion run including this DiCo baseline actually trains on individual reward, same
as the BO campaign). Still not a perfect apples-to-apples number -- eval uses the
deterministic/greedy policy over 200 episodes while the training curve is the noisy
exploring policy's raw single-iteration collection average, and the DiCo run trains a
shared-trunk+unshared-deviation model rather than the split-checkpoint experiment's
plain MLP -- but both are now genuinely per-step, per-agent reward, not an episode sum
next to a per-step average.
"""

import json
import re
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
from wandb.proto import wandb_internal_pb2 as pb
from wandb.sdk.internal import datastore

RUN_SCRIPTS = Path(__file__).resolve().parents[1] / "run_scripts"
GRAPH_DIR = Path(__file__).resolve().parent

BO_RESULTS_JSON = RUN_SCRIPTS / "gradps_results" / "dispersion_bo_results_20260915.json"
BO_LOG = RUN_SCRIPTS / "dispersion_bo_20260915.log"

DICO_BASELINE_JSON = (
    RUN_SCRIPTS
    / "outputs/2026-09-16/19-51-27"
    / "maddpg_dispersion_hetcontrolmlpempirical__cc877eaf_26_09_16-19_51_27"
    / "maddpg_dispersion_hetcontrolmlpempirical__cc877eaf_26_09_16-19_51_27.json"
)
DICO_TASK, DICO_ALGO, DICO_RETURN_KEY = "dispersion", "maddpg", "agents_return"
EPISODE_LEN_KEY = "eval/reward/episode_len_mean"
FRAMES_KEY = "counters/total_frames"

SWITCH_FRAME = 2_586_000
FRAMES_PER_ITER = 6_000

RUN_HEADER_PATTERN = re.compile(r"=== run (\d+): switch_frame=(\d+) ===")
RESUME_FROM_PATTERN = re.compile(r"resuming from (\d+) frames")
PHASE1_PATTERN = re.compile(r"mean return = ([\d.eE+-]+):\s*\d+%\|[^|]*\|\s*(\d+)/(\d+) \[")

# Same categorical roles as plot_dispersion_results.py: shared/phase-1 is always the
# muted gray dashed line; the split/phase-2 line takes a color from the fixed
# categorical order (slot 1, blue -- this is the only switch point plotted here); the
# DiCo baseline is always solid black, same as plot_dispersion_results.py.
SHARED_COLOR = "#898781"
SPLIT_COLOR = "#2a78d6"
BASELINE_COLOR = "#0b0b0b"
GRID_COLOR = "#e1e0d9"
TEXT_COLOR = "#0b0b0b"

FIGSIZE_IN = (5.5, 2.4)  # same native width as the other scripts in this directory --
# see plot_sampling_results.py's FIGSIZE_IN comment for why the width has to match.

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
    ax.spines["left"].set_color("#898781")
    ax.spines["bottom"].set_color("#898781")
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#52514e", length=2.5)
    ax.xaxis.set_major_formatter(frame_fmt)


def _wandb_binary_for(json_path: Path) -> Path:
    """The one run-*.wandb file living alongside a BenchMARL JSON log's directory."""
    run_dir = json_path.parent / "wandb"
    matches = sorted(run_dir.glob("run-*/run-*.wandb"))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected exactly one .wandb file under {run_dir}, found {matches}")
    return matches[0]


def _read_episode_len_by_frame(wandb_path: Path):
    """{total_frames: episode_len_mean} from one local wandb binary log -- same
    technique as plot_dispersion_results.py's _read_episode_len, keyed by frame here
    instead of returned as a separate parallel list, since it needs to be looked up per
    JSON eval step rather than plotted on its own."""
    ds = datastore.DataStore()
    ds.open_for_scan(str(wandb_path))

    by_frame = {}
    while True:
        data = ds.scan_data()
        if data is None:
            break
        rec = pb.Record()
        rec.ParseFromString(data)
        if rec.WhichOneof("record_type") != "history":
            continue
        row = {}
        for item in rec.history.item:
            k = "/".join(item.nested_key) if len(item.nested_key) else item.key
            if k in (EPISODE_LEN_KEY, FRAMES_KEY):
                row[k] = json.loads(item.value_json)
        if EPISODE_LEN_KEY in row and FRAMES_KEY in row:
            by_frame[row[FRAMES_KEY]] = row[EPISODE_LEN_KEY]
    return by_frame


def load_dico_baseline_curve():
    """(frames, per_step_reward) for the DiCo baseline -- each eval step's episode
    return divided by THAT step's own actual episode_len_mean (dispersion terminates
    early once every landmark is claimed, so this shrinks a lot over training -- see
    module docstring for why a fixed max_steps divisor is wrong here)."""
    log = json.loads(DICO_BASELINE_JSON.read_text())
    seed_log = log["vmas"][DICO_TASK][DICO_ALGO]["seed_0"]
    step_keys = sorted(
        (k for k in seed_log if k.startswith("step_")),
        key=lambda k: int(k.split("_")[1]),
    )
    episode_len_by_frame = _read_episode_len_by_frame(_wandb_binary_for(DICO_BASELINE_JSON))

    frames, per_step_reward = [], []
    for k in step_keys:
        frame = seed_log[k]["step_count"]
        episode_len = episode_len_by_frame[frame]  # KeyError if wandb/JSON logs desync
        episode_return = statistics.mean(seed_log[k][DICO_RETURN_KEY])
        frames.append(frame)
        per_step_reward.append(episode_return / episode_len)
    return frames, per_step_reward


def load_phase2_curve(switch_frame: int):
    """(frames, reward) for the post-split segment, exact -- see module docstring."""
    results = json.loads(BO_RESULTS_JSON.read_text())
    entry = next(r for r in results if r["switch_frame"] == switch_frame)
    history = entry["return_history"]
    frames = [switch_frame + (i + 1) * FRAMES_PER_ITER for i in range(len(history))]
    return frames, history, entry["final_return"]


def _base_frame_of(log_text: str, run_idx: int, run_start: int, block_end: int):
    """base_frame this run's phase 1 resumed from, or 0 if trained from scratch."""
    m = RESUME_FROM_PATTERN.search(log_text, run_start, block_end)
    return int(m.group(1)) if m else 0


def _run_blocks(log_text: str):
    """{switch_frame: (run_idx, base_frame, block_text)} for every run header in the log."""
    headers = list(RUN_HEADER_PATTERN.finditer(log_text))
    blocks = {}
    for i, h in enumerate(headers):
        run_idx, switch_frame = int(h.group(1)), int(h.group(2))
        block_start = h.end()
        block_end = headers[i + 1].start() if i + 1 < len(headers) else len(log_text)
        done_marker = log_text.find("phase 1 done", block_start, block_end)
        phase1_end = done_marker if done_marker != -1 else block_end
        base_frame = _base_frame_of(log_text, run_idx, block_start, phase1_end)
        blocks[switch_frame] = (run_idx, base_frame, log_text[block_start:phase1_end])
    return blocks


def load_phase1_curve(switch_frame: int):
    """(frames, reward) for the shared phase, stitched across the cache chain leading
    up to switch_frame -- see module docstring for why this can span multiple runs."""
    log_text = BO_LOG.read_text(encoding="utf-8", errors="replace")
    blocks = _run_blocks(log_text)

    chain = []
    target = switch_frame
    while target != 0:
        if target not in blocks:
            raise KeyError(f"no run in {BO_LOG.name} trained phase 1 up to {target} frames")
        run_idx, base_frame, block_text = blocks[target]
        chain.append((base_frame, target, block_text))
        target = base_frame
    chain.reverse()  # chronological: earliest (from-scratch) run first

    reward_by_iter = {}
    for _base_frame, _switch, block_text in chain:
        for val, it, _tot in PHASE1_PATTERN.findall(block_text):
            reward_by_iter[int(it)] = float(val)

    n_iters = switch_frame // FRAMES_PER_ITER
    missing = [i for i in range(1, n_iters + 1) if i not in reward_by_iter]
    if missing:
        raise ValueError(f"phase-1 stitch for switch={switch_frame} is missing iterations {missing[:5]}...")

    frames = [i * FRAMES_PER_ITER for i in range(1, n_iters + 1)]
    reward = [reward_by_iter[i] for i in range(1, n_iters + 1)]
    return frames, reward


def plot_switch_curve(ax, switch_frame: int):
    phase1_frames, phase1_reward = load_phase1_curve(switch_frame)
    phase2_frames, phase2_reward, final_return = load_phase2_curve(switch_frame)
    dico_frames, dico_reward = load_dico_baseline_curve()

    # keep the line continuous across the boundary
    join_frames = [phase1_frames[-1]] + phase2_frames
    join_reward = [phase1_reward[-1]] + phase2_reward

    ax.plot(dico_frames, dico_reward, color=BASELINE_COLOR, linewidth=1.1,
             label="DiCo baseline (desired_snd=6), per-step", zorder=2)
    ax.plot(phase1_frames, phase1_reward, color=SHARED_COLOR, linewidth=1.1,
             linestyle="--", label="Shared (Phase 1)", zorder=3)
    ax.plot(join_frames, join_reward, color=SPLIT_COLOR, linewidth=1.3,
             label=f"Split, unshared ({switch_frame / 1e6:g}M)", zorder=4)
    ax.axvline(switch_frame, color=SPLIT_COLOR, linestyle=":", linewidth=0.9, alpha=0.7, zorder=2)

    ax.annotate(
        f"final = {final_return:.4f}",
        xy=(phase2_frames[-1], phase2_reward[-1]), xytext=(-6, 10),
        textcoords="offset points", ha="right", fontsize=7, color=TEXT_COLOR,
    )
    ax.annotate(
        f"DiCo final = {dico_reward[-1]:.4f}",
        xy=(dico_frames[-1], dico_reward[-1]), xytext=(-6, -12),
        textcoords="offset points", ha="right", fontsize=7, color=TEXT_COLOR,
    )

    ax.set_xlim(0, phase2_frames[-1])
    ax.set_xlabel("Training frames")
    ax.set_ylabel("Per-step, per-agent reward")
    ax.set_title(
        f"Dispersion/MADDPG, switch @ {switch_frame / 1e6:g}M frames "
        "(best of 8-point BO campaign) vs. DiCo baseline",
        loc="left", pad=6,
    )
    style_axis(ax)
    ax.legend(loc="upper left", frameon=False, handletextpad=0.4, borderaxespad=0.2)


def main():
    switch_frame = SWITCH_FRAME

    fig, ax = plt.subplots(figsize=FIGSIZE_IN)
    plot_switch_curve(ax, switch_frame)
    fig.tight_layout()

    out_stem = f"dispersion_bo_switch_{SWITCH_FRAME}"
    fig.savefig(GRAPH_DIR / f"{out_stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(GRAPH_DIR / f"{out_stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved figure to {GRAPH_DIR / (out_stem + '.pdf')} and .png")


if __name__ == "__main__":
    main()
