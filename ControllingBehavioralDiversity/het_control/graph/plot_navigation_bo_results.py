"""Plot the navigation/IPPO switch-point Bayesian-optimization sweep, in the same
ICLR paper style as plot_navigation_results.py / plot_dispersion_results.py /
plot_sampling_results.py / plot_tag_results.py.

This is a separate analysis from plot_navigation_results.py's three hand-picked switch
points (1.2M/4.8M/9.6M, fixed post-split iteration budget) -- this script instead covers
the 1D GP + Expected Improvement search over 11 switch points, all trained to the same
fixed 10,020,000-frame TOTAL budget (protocol and full numbers in experiment-note.txt
section 14b). Two campaigns: campaign 1 searched [600K, 8.4M] and found its optimum
sitting at the range's own edge (600K); campaign 2 warm-started from campaign 1's points
and extended the range down to 60K, finding the true interior optimum at 300K.

Two panels:
  - Panel (a): final return (mean of the last 5 iterations of phase 2) vs. switch point,
    log-x, across all 11 evaluations. Marks the interior optimum at 300K frames, the
    near-peak plateau out to 840K, and the 60K point (splitting immediately is worse
    than the peak, not just worse than waiting a little).
  - Panel (b): a small-multiples grid, one mini axis per switch point (ordered
    ascending), of the recorded post-split reward trajectory against training frames on a
    shared 0-10.02M-frame / -0.1-1.05-reward scale.

Frame reconstruction for panel (b): the source JSON's return_history is logged once per
training iteration but carries no per-entry frame count -- comparing each list's length
against (total iterations - iterations before that run's switch) shows it is a phase-2-only
history (post-split), off by only a few iterations in most cases. Frames are reconstructed
here by anchoring the LAST entry to the shared 10,020,000-frame finish (every run trained
to the same total budget) and stepping backward by one on-policy iteration (60,000 frames)
per entry. This is an approximation good enough to place each curve on a shared axis, not
a ground-truth per-frame log -- see the docstring in the BO script itself
(run_scripts/bo_split_point_navigation.py) before relying on it for anything more precise.

Data: run_scripts/gradps_results/navigation_bo_results_seed0_extended.json.
Full write-up: experiment-note.txt section 14b.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

GRAPH_DIR = Path(__file__).resolve().parent
RUN_SCRIPTS = Path(__file__).resolve().parents[1] / "run_scripts"
BO_JSON = RUN_SCRIPTS / "gradps_results" / "navigation_bo_results_seed0_extended.json"

TOTAL_FRAMES = 10_020_000
ITER_FRAMES = 60_000
CAMPAIGN_2_FRAMES = {60_000, 300_000, 420_000}  # the 3 range-extension points; the
# remaining 8 are campaign 1's initial-range + EI-guided points. Not stored in the JSON
# itself, so re-derived here the same way as the published results dashboard.

SERIES_COLOR = "#2a78d6"
MUTED_COLOR = "#898781"
GRID_COLOR = "#e1e0d9"
TEXT_COLOR = "#0b0b0b"

FIGSIZE_IN = (5.5, 6.6)  # same native width as the other four scripts (see their
# FIGSIZE_IN comments) for consistent on-page font size when placed at
# \includegraphics[width=\linewidth]; height fits the summary panel plus the 3x4
# small-multiples grid below it.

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


def load_data():
    data = json.load(open(BO_JSON))
    data.sort(key=lambda d: d["switch_frame"])
    return data


def frame_fmt(x, _pos=None):
    if x >= 1e6:
        return f"{x / 1e6:g}M"
    if x >= 1e3:
        return f"{x / 1e3:g}K"
    return f"{x:g}"


def style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(MUTED_COLOR)
    ax.spines["bottom"].set_color(MUTED_COLOR)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#52514e", length=2.5)


def plot_summary(ax, data):
    frames = [d["switch_frame"] for d in data]
    returns = [d["final_return"] for d in data]
    peak = max(data, key=lambda d: d["final_return"])

    ax.axvspan(300_000, 840_000, color=SERIES_COLOR, alpha=0.08, linewidth=0, zorder=1)
    ax.axhline(peak["final_return"], color=MUTED_COLOR, linestyle=":", linewidth=0.8, zorder=1)
    ax.plot(frames, returns, color=SERIES_COLOR, linewidth=1.2, zorder=3)

    for d in data:
        is_peak = d is peak
        is_c2 = d["switch_frame"] in CAMPAIGN_2_FRAMES
        ax.plot(
            d["switch_frame"], d["final_return"],
            marker="o",
            markersize=5.5 if is_peak else 4,
            markerfacecolor="none" if (is_c2 and not is_peak) else SERIES_COLOR,
            markeredgecolor=SERIES_COLOR,
            markeredgewidth=1.1 if is_peak else 0.9,
            zorder=4,
        )

    ax.annotate(
        f"300K → {peak['final_return']:.3f}, peak",
        xy=(peak["switch_frame"], peak["final_return"]), xytext=(8, 10),
        textcoords="offset points", ha="left", fontsize=7, color=TEXT_COLOR,
    )
    low = next(d for d in data if d["switch_frame"] == 60_000)
    ax.annotate(
        f"60K → {low['final_return']:.3f}, too early",
        xy=(low["switch_frame"], low["final_return"]), xytext=(6, -20),
        textcoords="offset points", ha="left", fontsize=7, color=MUTED_COLOR,
    )
    hi = next(d for d in data if d["switch_frame"] == 8_400_000)
    ax.text(
        0.99, 0.03, f"8.4M → {hi['final_return']:.3f}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=TEXT_COLOR,
    )

    ax.set_xscale("log")
    ax.set_xlim(50_000, 10_000_000)
    ax.set_xticks([60_000, 100_000, 300_000, 1_000_000, 3_000_000, 8_400_000])
    ax.xaxis.set_major_formatter(frame_fmt)
    ax.set_ylim(0.55, 1.16)
    ax.set_xlabel("Switch point (frames, log scale)")
    ax.set_ylabel("Mean return, last 5 iters of phase 2")
    ax.set_title("(a) final return vs. switch point — 11 evaluations, 2 campaigns", loc="left", pad=6)
    style_axis(ax)

    legend_handles = [
        plt.Line2D([], [], marker="o", linestyle="", markerfacecolor=SERIES_COLOR,
                   markeredgecolor=SERIES_COLOR, markersize=4, label="campaign 1: [600K, 8.4M]"),
        plt.Line2D([], [], marker="o", linestyle="", markerfacecolor="none",
                   markeredgecolor=SERIES_COLOR, markersize=4, label="campaign 2: extended to [60K, 8.4M]"),
    ]
    ax.legend(handles=legend_handles, loc="lower left", frameon=False, handletextpad=0.4, borderaxespad=0.2)


def reconstruct_frames(history):
    n = len(history)
    return [TOTAL_FRAMES - (n - 1 - i) * ITER_FRAMES for i in range(n)]


def plot_multiples(fig, gs_cell, data):
    peak = max(data, key=lambda d: d["final_return"])
    n_cols, n_rows = 4, 3
    gs = gs_cell.subgridspec(n_rows, n_cols, hspace=0.55, wspace=0.25)

    for idx, d in enumerate(data):
        r, c = divmod(idx, n_cols)
        ax = fig.add_subplot(gs[r, c])
        frames = reconstruct_frames(d["return_history"])
        is_peak = d is peak

        ax.plot(frames, d["return_history"], color=SERIES_COLOR, linewidth=0.9, zorder=3)
        ax.plot(frames[-1], d["return_history"][-1], marker="o", markersize=2.2,
                 color=SERIES_COLOR, zorder=4)

        if is_peak:
            for spine in ax.spines.values():
                spine.set_color(SERIES_COLOR)
                spine.set_linewidth(1.0)

        label = frame_fmt(d["switch_frame"]) + (" (peak)" if is_peak else "")
        ax.set_title(label, loc="left", fontsize=6.5, fontweight="bold", color=TEXT_COLOR, pad=3)
        ax.set_title(f"{d['final_return']:.3f}", loc="right", fontsize=6.5, color=MUTED_COLOR, pad=3)

        ax.set_xlim(0, TOTAL_FRAMES)
        ax.set_ylim(-0.1, 1.05)
        ax.grid(axis="y", color=GRID_COLOR, linewidth=0.4, zorder=0)
        ax.set_axisbelow(True)
        for spine_name in ("top", "right"):
            ax.spines[spine_name].set_visible(False)
        if not is_peak:
            ax.spines["left"].set_color(MUTED_COLOR)
            ax.spines["bottom"].set_color(MUTED_COLOR)
        ax.tick_params(colors="#52514e", length=2.0, labelsize=6)

        if r == n_rows - 1 or idx == len(data) - 1:
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.xaxis.set_major_formatter(frame_fmt)
        else:
            ax.set_xticklabels([])
        if c == 0:
            ax.yaxis.set_major_locator(MaxNLocator(3))
        else:
            ax.set_yticklabels([])

    # blank the unused 12th cell (11 panels in a 4x3 grid)
    if len(data) < n_rows * n_cols:
        r, c = divmod(len(data), n_cols)
        ax = fig.add_subplot(gs[r, c])
        ax.axis("off")
        ax.text(
            0.02, 0.85,
            "line = post-split segment\nonly (own switch to\nshared 10.02M finish);\nblank space before it =\nunlogged shared phase",
            transform=ax.transAxes, ha="left", va="top", fontsize=6, color=MUTED_COLOR,
            linespacing=1.4,
        )


def main():
    data = load_data()

    fig = plt.figure(figsize=FIGSIZE_IN)
    gs_outer = fig.add_gridspec(3, 1, height_ratios=[1.3, 0.4, 2.3], hspace=0.1)

    ax_summary = fig.add_subplot(gs_outer[0])
    plot_summary(ax_summary, data)

    ax_label_b = fig.add_subplot(gs_outer[1])
    ax_label_b.axis("off")
    ax_label_b.text(
        0.0, 0.5, "(b) reward vs. training frames, by switch point (shared scale)",
        transform=ax_label_b.transAxes, fontsize=8, ha="left", va="center",
    )

    plot_multiples(fig, gs_outer[2], data)

    # position the shared axis labels from the multiples block's own gridspec cell,
    # rather than guessed figure-fraction coordinates, so they track the actual layout
    pos = gs_outer[2].get_position(fig)
    fig.text((pos.x0 + pos.x1) / 2, max(pos.y0 - 0.055, 0.005), "Training frames",
              fontsize=7.5, ha="center", va="bottom", color="#52514e")
    fig.text(max(pos.x0 - 0.06, 0.005), (pos.y0 + pos.y1) / 2, "Reward",
              fontsize=7.5, ha="left", va="center", rotation="vertical", color="#52514e")

    fig.savefig(GRAPH_DIR / "navigation_bo_results.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(GRAPH_DIR / "navigation_bo_results.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved figure to {GRAPH_DIR / 'navigation_bo_results.pdf'} and .png")


if __name__ == "__main__":
    main()
