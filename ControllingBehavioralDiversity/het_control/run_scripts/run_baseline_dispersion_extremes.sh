#!/bin/bash
# Two dispersion/MADDPG baselines that bookend the switch-point BO campaign
# (bo_split_point_dispersion.py, gradps_results/dispersion_bo_results_20260915.json):
# share_policy_params held fixed for the WHOLE run instead of switching partway.
#
#   1. always shared   -- share_policy_params=True  for all 12_240_000 frames
#   2. never shared     -- share_policy_params=False for all 12_240_000 frames
#
# Same TOTAL_BUDGET (12_240_000 frames) and seed (0) as the BO campaign, so these two
# points are directly comparable to its 8 switch-point evaluations. Unlike the BO
# campaign these are real named single runs (not an automated sweep), so wandb/json
# logging is left ON (het_control_experiment.yaml defaults: loggers=[wandb],
# create_json=True) per this project's convention -- see session_workflow_prefs memory.
#
# checkpoint_interval=2_040_000 (340 iterations) divides both off_policy_collected_
# frames_per_batch (6000) and max_n_frames (12_240_000) exactly -- 6 checkpoints each,
# for restart insurance, avoiding the "final checkpoint never written" trap.
#
# Run sequentially on one GPU to avoid the ~1.5x slowdown seen when two training jobs
# shared the L40S earlier in this project (dispersion_phase1_caching memory).
#
# Usage: nohup setsid ./run_baseline_dispersion_extremes.sh > baseline_extremes_20260917.log 2>&1 < /dev/null &

set -euo pipefail

PY=/users/6/xingx023/.conda/envs/dico2/bin/python
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MAX_N_FRAMES=12_240_000
CHECKPOINT_INTERVAL=2_040_000
SEED=0

echo "=== [1/2] always shared (share_policy_params=True, full budget) ==="
$PY "$HERE/run_split.py" --config-name=dispersion_maddpg_split_config \
    experiment.share_policy_params=True \
    experiment.restore_file=null \
    experiment.max_n_frames=$MAX_N_FRAMES \
    experiment.checkpoint_interval=$CHECKPOINT_INTERVAL \
    seed=$SEED
echo "=== [1/2] done ==="

echo "=== [2/2] never shared (share_policy_params=False, full budget) ==="
$PY "$HERE/run_split.py" --config-name=dispersion_maddpg_split_config \
    experiment.share_policy_params=False \
    experiment.restore_file=null \
    experiment.max_n_frames=$MAX_N_FRAMES \
    experiment.checkpoint_interval=$CHECKPOINT_INTERVAL \
    seed=$SEED
echo "=== [2/2] done ==="
