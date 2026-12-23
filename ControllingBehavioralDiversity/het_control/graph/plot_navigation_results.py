"""Plot results for the vmas/navigation switch-point sweep, in ICLR paper style.

Same figure style and layout convention as plot_tag_results.py / plot_sampling_results.py /
plot_dispersion_results.py: one panel per switch point, comparing that split branch against
the shared curve and the DiCo baseline. See project_navigation_ippo_split_plan memory note
for the full run history.

Reads the BenchMARL JSON logs (agents-group return over training frames) for:
  - the DiCo baseline at desired_snd=0.3 (the README's canonical navigation example) --
    run ippo_navigation_hetcontrolmlpempirical__77a1e931_26_09_11-23_45_03, final eval
    0.907. NOTE: a duplicate DiCo run (5791cc79, accidentally double-launched, killed
    after 4 eval steps) exists alongside it in outputs/2026-09-11/ -- not used here.
  - a second DiCo baseline at desired_snd=1.2 -- run
    ippo_navigation_hetcontrolmlpempirical__cbddfbb4_26_09_14-02_02_53, final eval 1.007.
    Launched twice with identical seed=0/config (fa88fcc1 on 09-13, cbddfbb4 as an
    explicit "rerun" on 09-14); both runs' JSON logs are byte-identical (md5
    4c66cd1f9abd453e...), consistent with this framework seeding torch/cuda
    deterministically -- using the later "rerun" one as canonical, the two are
    interchangeable.
  - the shared Phase-1 calibration run (0 -> 12M frames, share_policy_params=True). Unlike
    the other three tasks, this curve is essentially flat (0.50-0.59 noise band from ~600k
    frames on) rather than climbing -- full parameter sharing caps out well below the DiCo
    baseline here, expected since navigation gives each agent a distinct goal
    (agents_with_same_goal=1) and full sharing can't specialize. Plotted anyway for the
    same structural comparison as the other tasks.
  - the three split branches (switch @ 1.2M/4.8M/9.6M frames, seed 0, run to the full
    12M-frame budget). Each branch's own JSON holds its complete post-switch history (no
    interrupt/resume gap like the dispersion 1.2M branch), so no wandb stitching needed.

Curves are the raw per-step eval means (unsmoothed) -- matching what the JSON logs and
wandb both report.

Two metric rows: agent return (top, from the local JSON logs) and eval episode length mean
(bottom). The local BenchMARL JSON logs only carry step_count/agents_return/return --
`eval/reward/episode_len_mean` is not written there, so the bottom row is read straight out
of each run's local wandb binary (`wandb/run-*/run-*.wandb`, parsed offline via
`wandb.sdk.internal.datastore` -- no network/login needed) instead of the JSON. Episode
length falls as training progresses (agents reach their goal and end the episode early
rather than running the full max_steps=100), so it is a second, independent read on the
same learning curve: shorter episodes should track higher returns.

Output is a vector PDF (`navigation_results.pdf`) for \\includegraphics in the paper, plus
a PNG preview. FIGSIZE_IN width matches the other three scripts' 5.5in so that every figure
in the paper renders fonts at the same on-page size when placed at \\includegraphics[width=
\\linewidth] -- see plot_sampling_results.py's FIGSIZE_IN comment for why the width, not
just the font size, has to match across figures. Figure height is doubled (two rows) plus
the extra pad the two-line legend already needed.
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
    / "outputs/2026-09-11/23-45-03"
    / "ippo_navigation_hetcontrolmlpempirical__77a1e931_26_09_11-23_45_03"
    / "ippo_navigation_hetcontrolmlpempirical__77a1e931_26_09_11-23_45_03.json"
)

DICO_BASELINE_SND12_JSON = (
    RUN_SCRIPTS
    / "outputs/2026-09-14/02-02-52"
    / "ippo_navigation_hetcontrolmlpempirical__cbddfbb4_26_09_14-02_02_53"
    / "ippo_navigation_hetcontrolmlpempirical__cbddfbb4_26_09_14-02_02_53.json"
)

SHARED_CALIBRATION_JSON = (
    RUN_SCRIPTS
    / "outputs/2026-09-12/00-18-11"
    / "ippo_navigation_mlp__4429cedb_26_09_12-00_18_12"
    / "ippo_navigation_mlp__4429cedb_26_09_12-00_18_12.json"
)

SWITCH_POINTS = [1_200_000, 4_800_000, 9_600_000]
BRANCH_JSON = {
    switch: RUN_SCRIPTS
    / "outputs/branches"
    / f"navigation_ippo_split_{switch}_seed0"
    / f"navigation_ippo_split_{switch}_seed0.json"
    for switch in SWITCH_POINTS
}

TASK, ALGO, RETURN_KEY = "navigation", "ippo", "agents_return"
EPISODE_LEN_KEY = "eval/reward/episode_len_mean"
FRAMES_KEY = "counters/total_frames"

# Same fixed categorical order and roles as the other three scripts: slot 1 (blue) is
# always the earliest switch point, slot 2 (orange) the next, etc. The two DiCo baselines
# (snd=0.3, snd=1.2) share the near-black baseline role but are distinguished by line
# style rather than added as a new categorical color, since they are two readings of the
# same reference quantity, not another split arm.
BASELINE_COLOR = "#0b0b0b"
BASELINE_SND12_COLOR = "#8b2f2f"
SHARED_COLOR = "#898781"
SPLIT_COLORS = {1_200_000: "#2a78d6", 4_800_000: "#eb6834", 9_600_000: "#1baf7a"}
GRID_COLOR = "#e1e0d9"

FIGSIZE_IN = (5.5, 3.7)  # same native width as the other three scripts -- see their
# FIGSIZE_IN comments; keeps on-page font size consistent when all figures are placed at
# \includegraphics[width=\linewidth] regardless of how many panels each one has. Height
# is roughly doubled from the single-row 1.95in to fit the second (episode length) row.
PANEL_LABELS = ["(a)", "(b)", "(c)"]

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


def load_return_curve(json_path: Path):
    """Return (frames, mean_return) sorted by frame, for seed_0."""
    log = json.load(open(json_path))
    seed_log = log["vmas"][TASK][ALGO]["seed_0"]
    step_keys = sorted(
        (k for k in seed_log if k.startswith("step_")),
        key=lambda k: int(k.split("_")[1]),
    )
    frames = [seed_log[k]["step_count"] for k in step_keys]
    means = [statistics.mean(seed_log[k][RETURN_KEY]) for k in step_keys]
    return frames, means


def _wandb_binary_for(json_path: Path) -> Path:
    """The one run-*.wandb file living alongside a BenchMARL JSON log's directory."""
    run_dir = json_path.parent / "wandb"
    matches = sorted(run_dir.glob("run-*/run-*.wandb"))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected exactly one .wandb file under {run_dir}, found {matches}")
    return matches[0]


def load_episode_len_curve(json_path: Path):
    """Return (frames, episode_len_mean) sorted by frame, read from the run's local wandb
    binary log (not the BenchMARL JSON, which doesn't carry this metric). Parsed offline,
    no network/login needed.
    """
    ds = datastore.DataStore()
    ds.open_for_scan(str(_wandb_binary_for(json_path)))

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
    frames = [f for f, _ in points]
    means = [m for _, m in points]
    return frames, means


def style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#898781")
    ax.spines["bottom"].set_color("#898781")
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#52514e", length=2.5)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x / 1e6:g}M")


def plot_row(axes, panel_labels, curve_loader, baseline, baseline12, shared, branch, titled):
    baseline_frames, baseline_means = curve_loader(baseline)
    baseline12_frames, baseline12_means = curve_loader(baseline12)
    shared_frames, shared_means = curve_loader(shared)

    for ax, switch, panel_label in zip(axes, SWITCH_POINTS, panel_labels):
        color = SPLIT_COLORS[switch]
        split_frames, split_means = curve_loader(branch[switch])

        ax.plot(
            baseline_frames, baseline_means,
            color=BASELINE_COLOR, linewidth=1.1, label="DiCo baseline (snd=0.3)",
        )
        ax.plot(
            baseline12_frames, baseline12_means,
            color=BASELINE_SND12_COLOR, linewidth=1.1, linestyle="-.",
            label="DiCo baseline (snd=1.2)",
        )
        ax.plot(
            shared_frames, shared_means,
            color=SHARED_COLOR, linewidth=1.1, linestyle="--", label="Shared (Phase 1)",
        )
        ax.plot(
            split_frames, split_means,
            color=color, linewidth=1.3, label=f"Split, unshared ({switch / 1e6:g}M)",
        )
        ax.axvline(switch, color=color, linestyle=":", linewidth=0.9, alpha=0.7)

        if titled:
            ax.set_title(f"{panel_label} switch @ {switch / 1e6:g}M frames", loc="left", pad=3)
        style_axis(ax)


def main():
    fig, axes = plt.subplots(2, 3, figsize=FIGSIZE_IN, sharey="row", sharex="col")

    plot_row(
        axes[0], PANEL_LABELS, load_return_curve,
        DICO_BASELINE_JSON, DICO_BASELINE_SND12_JSON, SHARED_CALIBRATION_JSON, BRANCH_JSON,
        titled=True,
    )
    plot_row(
        axes[1], PANEL_LABELS, load_episode_len_curve,
        DICO_BASELINE_JSON, DICO_BASELINE_SND12_JSON, SHARED_CALIBRATION_JSON, BRANCH_JSON,
        titled=False,
    )
    for ax in axes[1]:
        ax.set_xlabel("Training frames")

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
        bbox_to_anchor=(0.5, -0.06), handlelength=1.6, columnspacing=1.2,
    )
    fig.tight_layout(rect=[0, 0.09, 1, 1], w_pad=0.6, h_pad=1.0)

    fig.savefig(GRAPH_DIR / "navigation_results.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(GRAPH_DIR / "navigation_results.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved figure to {GRAPH_DIR / 'navigation_results.pdf'} and .png")


if __name__ == "__main__":
    main()
