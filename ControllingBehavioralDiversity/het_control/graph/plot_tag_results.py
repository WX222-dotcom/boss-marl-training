"""Plot results for the vmas/simple_tag experiments, in ICLR paper style.

Reads the BenchMARL JSON logs (adversary-group return over training frames) for:
  - the DiCo baseline (IPPO + HetControlMlpEmpirical, desired_snd=0.6)
  - the stock-Mlp shared calibration run (Phase 1 of the split-checkpoint thread)
  - the three split branches (Phase 2, continued unshared from 1.2M/4.8M/9.6M frames)

and saves a comparison figure: one panel per switch point, so each split branch is
compared against the shared curve and the DiCo baseline in isolation rather than all
three splits overlapping on a single noisy axis. Curves are the raw per-step eval means
(200-episode eval, unsmoothed) — matching what the JSON logs and wandb both report. See
experiment-note.txt and the project_tag_dico_baseline / project_tag_ippo_split_plan
memory notes for the run details.

No episode-length row here (unlike the other three task plots): simple_tag has no
early-termination condition, so eval episode length is a flat line at max_steps for
every curve — not an informative comparison for this task.

Output is a vector PDF (`tag_results.pdf`) for \\includegraphics in the paper, plus a
PNG at the same aspect ratio for quick preview. FIGSIZE_IN is set to a typical
single-column textwidth (5.5in) — check `\\the\\textwidth` in your compiled ICLR
template and adjust if it differs, so the figure is included near 100% width and the
declared font sizes below come out matching the body text (~9-10pt) rather than being
up- or down-scaled by \\includegraphics.
"""

import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt

RUN_SCRIPTS = Path(__file__).resolve().parents[1] / "run_scripts"

DICO_BASELINE_JSON = (
    RUN_SCRIPTS
    / "outputs/2026-09-10/14-08-20"
    / "ippo_simple_tag_hetcontrolmlpempirical__f5cdf32d_26_09_10-14_08_23"
    / "ippo_simple_tag_hetcontrolmlpempirical__f5cdf32d_26_09_10-14_08_23.json"
)

SHARED_CALIBRATION_JSON = (
    RUN_SCRIPTS
    / "outputs/2026-09-10/14-59-42"
    / "ippo_simple_tag_mlp__1d9ac5b8_26_09_10-14_59_44"
    / "ippo_simple_tag_mlp__1d9ac5b8_26_09_10-14_59_44.json"
)

SWITCH_POINTS = [1_200_000, 4_800_000, 9_600_000]
BRANCH_JSON = {
    switch: RUN_SCRIPTS
    / "outputs/branches"
    / f"simple_tag_ippo_split_{switch}"
    / f"simple_tag_ippo_split_{switch}.json"
    for switch in SWITCH_POINTS
}

# Fixed categorical order (colorblind-validated), used in this fixed order only.
BASELINE_COLOR = "#0b0b0b"
SHARED_COLOR = "#898781"
SPLIT_COLORS = {1_200_000: "#2a78d6", 4_800_000: "#eb6834", 9_600_000: "#1baf7a"}
GRID_COLOR = "#e1e0d9"

FIGSIZE_IN = (5.5, 1.95)  # width = typical ICLR single-column \textwidth; check and adjust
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


def load_adversary_curve(json_path: Path):
    """Return (frames, mean_adversary_return) sorted by frame, for seed_0."""
    log = json.load(open(json_path))
    seed_log = log["vmas"]["simple_tag"]["ippo"]["seed_0"]
    step_keys = sorted(
        (k for k in seed_log if k.startswith("step_")),
        key=lambda k: int(k.split("_")[1]),
    )
    frames = [seed_log[k]["step_count"] for k in step_keys]
    means = [statistics.mean(seed_log[k]["adversary_return"]) for k in step_keys]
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
    baseline_frames, baseline_means = load_adversary_curve(DICO_BASELINE_JSON)
    shared_frames, shared_means = load_adversary_curve(SHARED_CALIBRATION_JSON)

    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE_IN, sharey=True)

    for ax, switch, panel_label in zip(axes, SWITCH_POINTS, PANEL_LABELS):
        color = SPLIT_COLORS[switch]
        split_frames, split_means = load_adversary_curve(BRANCH_JSON[switch])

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

    axes[0].set_ylabel("Adversary return")
    # Each panel's split curve has a distinct color and its own label (one per switch
    # point), so the legend must be gathered across all three panels, not just axes[0]
    # -- otherwise only the first (blue) split entry ever appears.
    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(
        handles, labels, loc="lower center", ncol=3, frameon=False,
        bbox_to_anchor=(0.5, -0.16), handlelength=1.6, columnspacing=1.2,
    )
    fig.tight_layout(rect=[0, 0.14, 1, 1], w_pad=0.6)

    out_dir = Path(__file__).resolve().parent
    fig.savefig(out_dir / "tag_results.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_dir / "tag_results.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved figure to {out_dir / 'tag_results.pdf'} and .png")


if __name__ == "__main__":
    main()
