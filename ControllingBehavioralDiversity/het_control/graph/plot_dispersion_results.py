"""Plot results for the vmas/dispersion switch-point sweep, in ICLR paper style.

Same figure style and layout convention as plot_tag_results.py / plot_sampling_results.py:
one panel per switch point, comparing that split branch against the shared curve and a
reference baseline. See experiment-note.txt sections 3/9/11/12 for the full run history.

Reads the BenchMARL JSON logs (agents-group return over training frames) for:
  - the DiCo baseline (MADDPG + HetControlMlpEmpirical, desired_snd=6) -- run
    maddpg_dispersion_hetcontrolmlpempirical__2c4078bb_26_08_18-23_09_08. NOTE:
    experiment-note.txt section 13 says this was "killed at iteration 10/1667, not yet
    run to completion" -- that note is STALE. Checked 2026-09-12: the run's own JSON log
    has 83 eval steps out to 9,960,000 frames, and wandb confirms `state=finished`,
    `counters/total_frames=10,002,000`, final eval 0.9825, matching the local JSON's last
    value exactly. Someone relaunched and completed it after that note was written and
    never updated the runbook. See [[project_dispersion_dico_baseline]].
  - the continuous shared Phase-1 run (0 -> 4.8M frames, never split)
  - three of the four split branches (switch @ 2.4M/3.6M/4.8M frames, seed 726186, run to
    the full 10.2M-frame budget)

NOT plotted here (to keep the same 3-line-per-panel structure as the other two task
figures): the separately-restored "never-split baseline" control
(outputs/branches/maddpg_dispersion_shared_1200000_v2/, restored @1.2M -> 10.2M, final
0.860) that experiment-note.txt sections 9/11 use to isolate the effect of splitting from
restore-mechanics artifacts. That comparison is still valid and documented there; it's
just a different, narrower question than the DiCo-vs-split-checkpoint story this figure
tells, and a 4th line per panel was crowding the small-multiples layout.

SWITCH @ 1.2M EXCLUDED (panel dropped 2026-09-14, per user request: "for dispersion,
exclude (a)"). That branch was interrupted mid-training and resumed, and both its return
and episode-length histories have documented gaps as a result (experiment-note.txt
section 12, "NEW TRAP FOUND HERE"; the return curve needed a cached wandb pull to patch
the pre-resume segment, data/dispersion_split_1200000_pre_resume_wandb.json, and the
episode-length curve has no recovery path at all past 9.6M frames since the post-resume
wandb run only logged eval videos, not scalars). Dropping this one panel avoids asking
the reader to reconcile a shorter/patched curve against the other three panels' clean
full-budget data. The remaining three panels (2.4M/3.6M/4.8M) are all single, uninterrupted
runs with complete history in both metrics. If this branch's data is ever needed again
(e.g. a supplementary-material full sweep), the stitching logic this module used to carry
is preserved in git history on this file, dated ~2026-09-14.

Curves are the raw per-step eval means (200-episode eval, unsmoothed) -- matching what
the JSON logs and wandb both report.

Two metric rows: agent return (top, from the local JSON logs) and eval episode length
mean (bottom). `eval/reward/episode_len_mean` isn't in the local BenchMARL JSON logs at
all, so the bottom row is read straight out of each run's local wandb binary
(`wandb/run-*/run-*.wandb`, parsed offline via `wandb.sdk.internal.datastore` -- no
network/login needed).

Output is a vector PDF (`dispersion_results.pdf`) for \\includegraphics in the paper, plus
a PNG preview. FIGSIZE_IN width matches the other two scripts' 5.5in so that every figure
in the paper renders fonts at the same on-page size when placed at \\includegraphics[width=
\\linewidth] -- see plot_sampling_results.py's FIGSIZE_IN comment for why the width, not
just the font size, has to match across figures. Height is roughly doubled from the
single-row 1.95in to fit the second (episode length) row.
"""

import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
from wandb.proto import wandb_internal_pb2 as pb
from wandb.sdk.internal import datastore

RUN_SCRIPTS = Path(__file__).resolve().parents[1] / "run_scripts"
GRAPH_DIR = Path(__file__).resolve().parent

DICO_BASELINE_JSON = (
    RUN_SCRIPTS
    / "outputs/2026-08-18/23-09-08"
    / "maddpg_dispersion_hetcontrolmlpempirical__2c4078bb_26_08_18-23_09_08"
    / "maddpg_dispersion_hetcontrolmlpempirical__2c4078bb_26_08_18-23_09_08.json"
)

SHARED_CONTINUOUS_JSON = (
    RUN_SCRIPTS
    / "outputs/2026-08-11/15-17-59"
    / "maddpg_dispersion_mlp__dfc1e2e9_26_08_11-15_18_00"
    / "maddpg_dispersion_mlp__dfc1e2e9_26_08_11-15_18_00.json"
)

SWITCH_POINTS = [2_400_000, 3_600_000, 4_800_000]
BRANCH_JSON = {
    switch: RUN_SCRIPTS
    / "outputs/branches"
    / f"maddpg_dispersion_split_{switch}_seed726186"
    / f"maddpg_dispersion_split_{switch}_seed726186.json"
    for switch in SWITCH_POINTS
}

TASK, ALGO, RETURN_KEY = "dispersion", "maddpg", "agents_return"
EPISODE_LEN_KEY = "eval/reward/episode_len_mean"
FRAMES_KEY = "counters/total_frames"

# Same fixed categorical order and roles as the other two scripts: slot 1 (blue) would be
# the earliest switch point, but that's the excluded 1.2M panel here, so this figure
# starts at slot 2 (orange).
BASELINE_COLOR = "#0b0b0b"
SHARED_COLOR = "#898781"
SPLIT_COLORS = {
    2_400_000: "#eb6834",
    3_600_000: "#1baf7a",
    4_800_000: "#eda100",
}
GRID_COLOR = "#e1e0d9"

FIGSIZE_IN = (5.5, 3.7)  # same native width as the other two scripts -- see their
# FIGSIZE_IN comments; keeps on-page font size consistent when all figures are placed
# at \includegraphics[width=\linewidth] regardless of how many panels each one has.
PANEL_LABELS = ["(a)", "(b)", "(c)"]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,  # embed as real (editable, searchable) fonts, not Type 3
    "ps.fonttype": 42,
})


def load_return_curve(json_path: Path, seed_key: str):
    """Return (frames, mean_return) sorted by frame, for the given seed."""
    log = json.load(open(json_path))
    seed_log = log["vmas"][TASK][ALGO][seed_key]
    step_keys = sorted(
        (k for k in seed_log if k.startswith("step_")),
        key=lambda k: int(k.split("_")[1]),
    )
    frames = [seed_log[k]["step_count"] for k in step_keys]
    means = [statistics.mean(seed_log[k][RETURN_KEY]) for k in step_keys]
    return frames, means


def load_split_curve(switch: int):
    """Per-switch-point split return curve."""
    return load_return_curve(BRANCH_JSON[switch], "seed_726186")


def _wandb_binary_for(json_path: Path) -> Path:
    """The one run-*.wandb file living alongside a BenchMARL JSON log's directory."""
    run_dir = json_path.parent / "wandb"
    matches = sorted(run_dir.glob("run-*/run-*.wandb"))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected exactly one .wandb file under {run_dir}, found {matches}")
    return matches[0]


def _read_episode_len(wandb_path: Path):
    """(frames, episode_len_mean) sorted by frame, from one local wandb binary log."""
    ds = datastore.DataStore()
    ds.open_for_scan(str(wandb_path))

    points = []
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
            points.append((row[FRAMES_KEY], row[EPISODE_LEN_KEY]))

    points.sort(key=lambda p: p[0])
    return [f for f, _ in points], [m for _, m in points]


def load_episode_len_curve(json_path: Path):
    """(frames, episode_len_mean) for a run whose wandb log lives alongside its JSON."""
    return _read_episode_len(_wandb_binary_for(json_path))


def load_split_episode_len_curve(switch: int):
    """Per-switch-point split episode-length curve."""
    return load_episode_len_curve(BRANCH_JSON[switch])


def style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#898781")
    ax.spines["bottom"].set_color("#898781")
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#52514e", length=2.5)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x / 1e6:g}M")


def plot_row(axes, baseline_curve, shared_curve, split_curve_fn, titled):
    for ax, switch, panel_label in zip(axes, SWITCH_POINTS, PANEL_LABELS):
        color = SPLIT_COLORS[switch]
        split_frames, split_means = split_curve_fn(switch)

        ax.plot(
            baseline_curve[0], baseline_curve[1],
            color=BASELINE_COLOR, linewidth=1.1, label="DiCo baseline",
        )
        ax.plot(
            shared_curve[0], shared_curve[1],
            color=SHARED_COLOR, linewidth=1.1, linestyle="--", label="Shared (Phase 1)",
        )
        ax.plot(
            split_frames, split_means,
            color=color, linewidth=1.3, label=f"Split, unshared ({switch / 1e6:g}M)",
        )
        ax.axvline(switch, color=color, linestyle=":", linewidth=0.9, alpha=0.7)

        if titled:
            ax.set_title(f"{panel_label} {switch / 1e6:g}M", loc="left", pad=3)
        style_axis(ax)


def main():
    fig, axes = plt.subplots(2, 3, figsize=FIGSIZE_IN, sharey="row", sharex="col")

    plot_row(
        axes[0],
        load_return_curve(DICO_BASELINE_JSON, "seed_0"),
        load_return_curve(SHARED_CONTINUOUS_JSON, "seed_0"),
        load_split_curve,
        titled=True,
    )
    plot_row(
        axes[1],
        load_episode_len_curve(DICO_BASELINE_JSON),
        load_episode_len_curve(SHARED_CONTINUOUS_JSON),
        load_split_episode_len_curve,
        titled=False,
    )

    fig.supxlabel("Training frames", fontsize=8, y=0.1)
    axes[0, 0].set_ylabel("Agent return")
    axes[1, 0].set_ylabel("Eval episode length")
    # Each panel's split curve has a distinct color and its own label (one per switch
    # point), so the legend must be gathered across all three panels in the row, not
    # just axes[0, 0] -- otherwise only the first (blue) split entry ever appears.
    handles, labels = [], []
    for ax in axes[0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(
        handles, labels, loc="lower center", ncol=3, frameon=False,
        bbox_to_anchor=(0.5, 0.0), handlelength=1.6, columnspacing=1.2,
    )
    fig.tight_layout(rect=[0, 0.17, 1, 1], w_pad=0.5, h_pad=1.0)

    fig.savefig(GRAPH_DIR / "dispersion_results.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(GRAPH_DIR / "dispersion_results.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved figure to {GRAPH_DIR / 'dispersion_results.pdf'} and .png")


if __name__ == "__main__":
    main()
