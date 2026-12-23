#!/bin/bash
# Launch the dispersion/MADDPG phase-2 arms concurrently on one GPU.
#
# CONCURRENCY IS NOT FREE -- corrected 2026-08-11 by measuring the real arms.
#   The earlier claim here (12-17% GPU for one run, so 4 fit at full speed) was wrong.
#   Measured on the A40, steady state, s/iter per run and aggregate throughput:
#       1 run   8.8 s/it   0.114 it/s   (phase 1, solo)
#       2 runs 13.2 s/it   0.152 it/s   GPU already at 86%
#       4 runs 22.0 s/it   0.182 it/s   GPU saturated
#   Throughput ceilings out near 0.18 it/s: past two runs you are queueing on the GPU,
#   not parallelising. The bottleneck is the GPU, not the 16 CPU cores.
#
#   PLAN BY TOTAL WORK, NOT BY ARM COUNT. Wall time ~= (sum of iterations) / 0.18 it/s.
#   All six arms from a fresh start is ~7200 iters ~= 11 h, which does NOT fit an 8 h job.
#   Raising MAX_CONCURRENT does not help; it only delays every arm equally.
#
# ARMS: four split arms branching at iterations 200/400/600/800, plus PAIRED control arms
# that restart at the same iteration with sharing left on. All run to the same
# 10_200_000-frame budget, so they are directly comparable on counters/total_frames.
#
# Launch this DETACHED, or the last arms never start: the four earliest are nohup'd and
# survive a hangup, but the throttle loop below lives in this script, so killing the
# parent shell leaves the queued arms unlaunched:
#     nohup setsid ./launch_arms_dispersion.sh > ~/split_runs/launcher.log 2>&1 &
#
# NOTE ON THE BUDGET: 10_200_000 = 17 * 600_000, so the final checkpoint actually gets
# written. Experiment.run() saves only when total_frames % checkpoint_interval == 0 and
# close() does NOT force a final save (experiment.py:615-623), so the 10_000_000 in the
# original runbook would have ended each arm with its last checkpoint at 9_600_000 and
# the final trained policy never saved.
#
# Usage:  ./launch_arms_dispersion.sh                    # every arm
#         ./launch_arms_dispersion.sh split_200 split_400   # only the named arms
#         MAX_CONCURRENT=2 ./launch_arms_dispersion.sh
#
# MAX_CONCURRENT only counts arms THIS invocation started. If other arms are already
# running from an earlier invocation, subtract them yourself.

set -uo pipefail

PY=/users/6/xingx023/.conda/envs/dico2/bin/python
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BRANCHES="$HERE/outputs/branches"
LOGS="$HOME/split_runs"
CONFIG=dispersion_maddpg_split_config

MAX_N_FRAMES=10_200_000
MAX_CONCURRENT=${MAX_CONCURRENT:-4}
# Must match SUFFIX in split_all_dispersion.sh -- see the wandb-run-id note there.
SUFFIX=${SUFFIX:-_v2}

mkdir -p "$LOGS"
cd "$HERE"

# arm_name : branch folder : checkpoint frames : share_policy_params
#
# Each control_N is the partner of split_N: same restart frame, same number of remaining
# iterations, sharing left ON. split_N minus control_N is the effect of splitting alone.
#
# ORDER MATTERS. With MAX_CONCURRENT slots, the longest arms must start first or the
# tail runs alone: iterations remaining to 10.2M are 1500/1300/1100/900 for restarts at
# 200/400/600/800, i.e. roughly 3.7/3.2/2.7/2.2 h solo at the measured 8.8 s/iter.
ARMS=(
    "split_200:maddpg_dispersion_split_1200000:1200000:False"
    "control_200:maddpg_dispersion_shared_1200000:1200000:True"
    "split_400:maddpg_dispersion_split_2400000:2400000:False"
    "split_600:maddpg_dispersion_split_3600000:3600000:False"
    "split_800:maddpg_dispersion_split_4800000:4800000:False"
    "control_800:maddpg_dispersion_shared_4800000:4800000:True"
)

WANTED=("$@")          # empty = all arms

# Count arms started by THIS script that are still alive.
# Do NOT use `jobs -rp` here: in a detached, non-interactive shell (nohup setsid ...) the
# jobs table is not visible from the command-substitution subshell, so it reports zero and
# the throttle silently does nothing -- every arm launches at once. Found the hard way
# 2026-08-11. Polling the recorded PIDs works everywhere.
running_count() {
    local n=0 p
    for p in "${pids[@]:-}"; do
        [[ -n "$p" ]] && kill -0 "$p" 2>/dev/null && n=$((n + 1))
    done
    echo "$n"
}

pids=()
for spec in "${ARMS[@]}"; do
    IFS=: read -r arm branch frames share <<< "$spec"
    branch="$branch$SUFFIX"
    ckpt="$BRANCHES/$branch/checkpoints/checkpoint_$frames.pt"

    if [[ ${#WANTED[@]} -gt 0 ]] && [[ ! " ${WANTED[*]} " == *" $arm "* ]]; then
        continue
    fi

    if [[ ! -f "$ckpt" ]]; then
        echo "SKIP $arm -- missing $ckpt (run split_all_dispersion.sh first)"
        continue
    fi

    # Throttle to MAX_CONCURRENT running jobs.
    while [[ $(running_count) -ge $MAX_CONCURRENT ]]; do sleep 20; done

    echo "LAUNCH $arm  (share_policy_params=$share, from frame $frames -> $MAX_N_FRAMES)"
    nohup $PY run_split.py --config-name=$CONFIG \
        experiment.share_policy_params=$share \
        experiment.restore_file="$ckpt" \
        experiment.max_n_frames=$MAX_N_FRAMES \
        > "$LOGS/arm_$arm.log" 2>&1 &
    pids+=($!)
    sleep 10          # stagger startup so they do not all build envs at once
done

echo
echo "${#pids[@]} arms launched. Logs: $LOGS/arm_*.log"
echo "Checkpoints land in each arm's OWN branch folder under $BRANCHES,"
echo "not in the hydra output dir (experiment.py:491)."
echo
wait
echo "All arms finished."
