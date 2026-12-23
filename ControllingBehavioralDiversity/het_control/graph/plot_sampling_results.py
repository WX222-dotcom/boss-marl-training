"""Plot results for the vmas/sampling experiments, in ICLR paper style.

Same figure style and layout convention as plot_tag_results.py: one panel per switch
point, comparing that split branch against the shared curve and the DiCo baseline.

Reads the BenchMARL JSON logs (agents-group return over training frames) for:
  - the DiCo baseline (IDDPG + HetControlMlpEmpirical, desired_snd=5)
  - the stock-Mlp shared calibration run (Phase 1/3 of the split-checkpoint thread)
  - the two split branches (Phase 2, continued unshared from 300k/600k frames)

Curves are the raw per-step eval means (200-episode eval, unsmoothed) — matching what the
JSON logs and wandb both report. See project_sampling_iddpg_experiment /
project_sampling_split_iddpg_plan memory notes for the run details. Output is a vector
PDF (`sampling_results.pdf`) for
\\includegraphics in the paper, plus a PNG at the same aspect ratio for quick preview.
FIGSIZE_IN width matches plot_tag_results.py's assumption of a 5.5in single-column
\\textwidth — check `\\the\\textwidth` in your compiled ICLR template and adjust both
scripts together if it differs.

No episode-length row here (unlike the dispersion/navigation task plots): sampling has
no early-termination condition, so eval episode length is a flat line at max_steps for
every curve — not an informative comparison for this task (same reasoning as tag, which
had its episode-length row removed for the same reason).
"""

import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt

RUN_SCRIPTS = Path(__file__).resolve().parents[1] / "run_scripts"

DICO_BASELINE_JSON = (
    RUN_SCRIPTS
    / "outputs/2026-09-09/23-04-56"
    / "iddpg_sampling_hetcontrolmlpempirical__3f8d0bdc_26_09_09-23_05_00"
    / "iddpg_sampling_hetcontrolmlpempirical__3f8d0bdc_26_09_09-23_05_00.json"
)

SHARED_CALIBRATION_JSON = (
    RUN_SCRIPTS
    / "outputs/2026-09-10/09-20-03"
    / "iddpg_sampling_mlp__b1f5eaac_26_09_10-09_20_09"
    / "iddpg_sampling_mlp__b1f5eaac_26_09_10-09_20_09.json"
)

SWITCH_POINTS = [300_000, 600_000]
BRANCH_JSON = {
    switch: RUN_SCRIPTS
    / "outputs/branches"
    / f"sampling_iddpg_split_{switch}"
    / f"sampling_iddpg_split_{switch}.json"
    for switch in SWITCH_POINTS
}

TASK, ALGO, RETURN_KEY = "sampling", "iddpg", "agents_return"

# Same fixed categorical order and roles as plot_tag_results.py: slot 1 (blue) is
# always the earliest switch point, slot 2 (orange) the next, etc.
BASELINE_COLOR = "#0b0b0b"
SHARED_COLOR = "#898781"
SPLIT_COLORS = {300_000: "#2a78d6", 600_000: "#eb6834"}
GRID_COLOR = "#e1e0d9"

FIGSIZE_IN = (5.5, 1.95)  # same width as plot_tag_results.py, NOT scaled down for fewer
# panels: every figure in the paper is meant to be placed at \includegraphics[width=
# \linewidth], which rescales the whole PDF (fonts included) by linewidth/native-width.
# Keeping every figure's native width equal to that assumed \linewidth (5.5in) keeps the
# scale factor at 1x everywhere, so the declared 8pt fonts render at the same on-page
# size across figures regardless of panel count - only the panels get roomier.
PANEL_LABELS = ["(a)", "(b)"]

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


def style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#898781")
    ax.spines["bottom"].set_color("#898781")
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#52514e", length=2.5)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x / 1e6:g}M")


def main():
    baseline_frames, baseline_means = load_return_curve(DICO_BASELINE_JSON)
    shared_frames, shared_means = load_return_curve(SHARED_CALIBRATION_JSON)

    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_IN, sharey=True)

    for ax, switch, panel_label in zip(axes, SWITCH_POINTS, PANEL_LABELS):
        color = SPLIT_COLORS[switch]
        split_frames, split_means = load_return_curve(BRANCH_JSON[switch])

        ax.plot(
            baseline_frames, baseline_means,
            color=BASELINE_COLOR, linewidth=1.1, label="DiCo baseline",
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

        ax.set_title(f"{panel_label} switch @ {switch / 1e6:g}M frames", loc="left", pad=3)
        ax.set_xlabel("Training frames")
        style_axis(ax)

    axes[0].set_ylabel("Return")
    # Each panel's split curve has a distinct color and its own label (one per switch
    # point), so the legend must be gathered across both panels, not just axes[0] --
    # otherwise only the first (blue) split entry ever appears.
    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(
        handles, labels, loc="lower center", ncol=3, frameon=False,
        bbox_to_anchor=(0.5, -0.14), handlelength=1.6, columnspacing=1.2,
    )
    fig.tight_layout(rect=[0, 0.1, 1, 1], w_pad=0.6)

    out_dir = Path(__file__).resolve().parent
    fig.savefig(out_dir / "sampling_results.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_dir / "sampling_results.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved figure to {out_dir / 'sampling_results.pdf'} and .png")


if __name__ == "__main__":
    main()
