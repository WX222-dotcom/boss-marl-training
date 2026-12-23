"""Vmas/sampling IDDPG: BO-optimal split vs. DiCo, per-agent reward.

Same family as plot_navigation_shared_split_dico.py / plot_dispersion_shared_split_dico.py
/ plot_tag_shared_split_dico.py, for the sampling task. Only TWO curves here, not four --
per the user's explicit choice, since neither "shared (all the time)" nor "never shared"
has a clean matched-budget (4,800,000-frame) run to plot:
  - No full always-shared run at the BO campaign's 4,800,000-frame budget exists. The
    closest candidate, `iddpg_sampling_mlp__110391b2_26_09_22-01_38_45`, only reaches
    4,200,000 frames (600K short) -- a leftover/partial run from the campaign's own
    false-start restarts (see sampling-split-experiments memory note), not a dedicated
    baseline. The older dedicated calibration run only reached 2,400,000 frames
    (explicitly flagged in that memory note as "undertrained, not a valid no-split
    baseline").
  - No never-shared-from-frame-0 run exists at all for this task, same gap as tag.

Both remaining curves come from wandb (`heihu999-individual/benchmarl`), since wandb was
turned ON specifically for this BO campaign (a deliberate one-off exception to
session-workflow-prefs' "wandb off for sweeps" rule -- see sampling-split-experiments
memory note).

Metric: `collection/agents/reward/reward_mean`, single group "agents" (sampling is NOT
multi-group like tag -- no adversary/prey split), confirmed to be on the same raw scale
(~0.5-2.3) across both the old (pre-BO, different protocol) and new runs, so DiCo and the
BO split curve are comparable via this key despite predating/postdating the
mean-return-now-reward-mean redefinition.

Runs used (both seed 0):
  - BO-optimal split (switch @ 882,000): wandb run `sampling_bo_882000_run4_split`, the
    best of the campaign's 8-point BO search (final_return = last-5-iter mean = 2.3260,
    matches the campaign's own recorded value exactly). This run's history only logs its
    post-switch segment (starts at total_frames=888,000) -- phase 1 (0 -> 882,000,
    shared) is NOT plotted here, since no wandb run logs that exact segment under the
    current protocol/budget (unlike the navigation/dispersion versions of this figure,
    which could splice it in from a dedicated always-shared run). The gap is left blank
    and annotated, not interpolated or guessed.
  - DiCo: wandb run `iddpg_sampling_hetcontrolmlpempirical__3f8d0bdc_26_09_09-23_05_00`
    (desired_snd=5), full run to 5,010,000 frames -- 210,000 frames longer than the BO
    campaign's 4,800,000 budget, plotted as-is, not truncated or extrapolated. Final
    (last-5-iter mean) = 2.2906.

Per sampling-split-experiments memory note: this campaign's curve is noisy and NOT
unimodal -- a plateau from 210K-882K peaking at 882K, immediately followed by a dip at
978K-1.26M, single seed, no reruns done. Treat 882K as "a representative point in that
plateau," not a confidently-isolated optimum.

Output: sampling_split_dico.pdf / .png in this directory.
"""

import matplotlib.pyplot as plt
import wandb
from pathlib import Path

GRAPH_DIR = Path(__file__).resolve().parent

PROJECT = "heihu999-individual/benchmarl"
SPLIT_RUN = "sampling_bo_882000_run4_split"
DICO_RUN = "iddpg_sampling_hetcontrolmlpempirical__3f8d0bdc_26_09_09-23_05_00"
SPLIT_FRAME = 882_000

REWARD_KEY = "collection/agents/reward/reward_mean"
FRAMES_KEY = "counters/total_frames"

SPLIT_COLOR = "#2a78d6"
BASELINE_COLOR = "#0b0b0b"
GRID_COLOR = "#e1e0d9"
TEXT_COLOR = "#0b0b0b"
MUTED_COLOR = "#898781"

FIGSIZE_IN = (5.5, 2.6)  # same native width convention as the other plot_*.py scripts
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
    ax.spines["left"].set_color(MUTED_COLOR)
    ax.spines["bottom"].set_color(MUTED_COLOR)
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


def last5_mean(reward):
    return sum(reward[-5:]) / 5


def main():
    api = wandb.Api()

    dico_frames, dico_reward = pull_curve(api, DICO_RUN)
    split_frames, split_reward = pull_curve(api, SPLIT_RUN)

    fig, ax = plt.subplots(figsize=FIGSIZE_IN)

    ax.plot(dico_frames, dico_reward, color=BASELINE_COLOR, linewidth=1.1,
            label="DiCo (desired_snd=5)", zorder=2)
    ax.plot(split_frames, split_reward, color=SPLIT_COLOR, linewidth=1.3,
            label=f"BO-optimal split (switch @ {frame_fmt(SPLIT_FRAME)})", zorder=4)
    ax.axvline(SPLIT_FRAME, color=SPLIT_COLOR, linestyle=":", linewidth=0.9, alpha=0.7, zorder=2)

    ax.text(
        0.30, 0.06, "phase 1 (0→882K, shared)\nnot logged in wandb for this run — left blank",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=6.5, color=MUTED_COLOR,
        linespacing=1.3,
    )

    ax.text(0.98, 0.06, f"split final (last-5 mean) = {last5_mean(split_reward):.4f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=TEXT_COLOR)
    ax.text(0.98, 0.14, f"DiCo final (last-5 mean) = {last5_mean(dico_reward):.4f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=TEXT_COLOR)

    ax.set_xlim(0, 5_010_000)
    ax.set_xlabel("Training frames")
    ax.set_ylabel("Reward per agent, per step")
    ax.set_title(
        "Sampling/IDDPG: BO-optimal split vs. DiCo (per-agent reward, from wandb)",
        loc="left", pad=6,
    )
    style_axis(ax)
    ax.legend(loc="upper left", frameon=False, handletextpad=0.4, borderaxespad=0.2)

    fig.tight_layout()
    fig.savefig(GRAPH_DIR / "sampling_split_dico.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(GRAPH_DIR / "sampling_split_dico.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved figure to {GRAPH_DIR / 'sampling_split_dico.pdf'} and .png")


if __name__ == "__main__":
    main()
