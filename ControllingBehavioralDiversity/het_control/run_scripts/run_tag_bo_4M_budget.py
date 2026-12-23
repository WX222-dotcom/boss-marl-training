"""Re-run the simple_tag/IPPO switch-point BO campaign (see bo_split_point_tag.py and
memory/tag_split_experiments.md for the original 12M-frame-budget campaign) at a smaller
TOTAL_BUDGET=4,000,000 frames, per user request (2026-09-26) to go faster than the
original ~3h/12M-budget campaign.

Monkeypatches bo_split_point_tag.TOTAL_BUDGET rather than editing that file, so the
original 12M-budget script/behavior is left untouched for future use.

Search range scaled down from the original [60_000, 10_800_000] (90% of a 12M budget) to
[60_000, 3_000_000] (75% of the new 4M budget, chosen to leave >=17 iterations / 1.02M
frames of phase 2 even at the most extreme switch point, so the last-5-iteration mean
objective stays reasonably noise-damped everywhere in range -- the exact 90%-of-budget
ratio would leave only ~7 phase-2 iterations at the top of the range, too thin).

wandb: already ON by default for this script (no loggers=[]/create_json=False override
anywhere in bo_split_point_tag.py or simple_tag_ippo_split_config.yaml) -- nothing to
change here, this note just confirms it per the user's explicit request to turn it on.

Usage:
    python run_tag_bo_4M_budget.py
"""
import sys
from pathlib import Path

import bo_split_point_tag as bo

bo.TOTAL_BUDGET = 4_000_000

HERE = Path(__file__).resolve().parent
sys.argv = [
    "bo_split_point_tag.py",
    "--low", "60_000",
    "--high", "3_000_000",
    "--n-initial", "3",
    "--n-bo", "5",
    "--out", str(HERE / "gradps_results" / "tag_bo_results_4Mbudget_20260926.json"),
    "--branches-dir", str(HERE / "outputs" / "branches_bo_tag_4Mbudget_20260926"),
]
bo.main()
