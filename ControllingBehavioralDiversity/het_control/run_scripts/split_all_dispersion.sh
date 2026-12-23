#!/bin/bash
# Split the shared dispersion/MADDPG phase-1 checkpoints at every candidate switch point,
# and stage the control arm's checkpoint.
#
# Phase 1 runs shared to 4_800_000 frames (800 iterations) and checkpoints every 100
# iterations. The switch points are iterations 200/400/600/800.  Each split gets its OWN
# branch folder, because on restore BenchMARL derives the experiment name and log folder
# from restore_file.parent.parent (experiment.py:491) -- two arms sharing a folder would
# silently overwrite each other's checkpoints.
#
# Usage:  ./split_all_dispersion.sh [phase1_experiment_folder]
# With no argument it picks the most recent maddpg_dispersion_mlp__* under outputs/.

set -euo pipefail

PY=/users/6/xingx023/.conda/envs/dico2/bin/python
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BRANCHES="$HERE/outputs/branches"

# Candidate switch points, in frames: iterations 200/400/600/800 at 6000 frames/iter.
SWITCH_FRAMES=(1200000 2400000 3600000 4800000)
# Control arms: restart at the SAME frame but keep sharing. A control is the partner of
# one split arm -- same restart, same iteration, only sharing differs -- so the gap
# between the pair is the effect of splitting and nothing else. Without a partner at the
# same frame, a split arm's deficit could just be the restart itself (Adam moments are
# not checkpointed, so they reset), and early restarts cost more than late ones.
CONTROL_FRAMES=(1200000 4800000)
N_AGENTS=4

# BRANCH FOLDER SUFFIX -- bump this for every new generation of runs.
# On restore BenchMARL uses the branch folder name as the WANDB RUN ID (logger.py:68,
# id=experiment_name); only fresh runs get a timestamp from generate_exp_name. Re-using a
# folder name therefore RESUMES the earlier wandb run instead of creating a new one: the
# old run's steps are already occupied, the new data silently lands in the old run, and
# the charts keep showing the old values over the overlapping iterations. Hit on
# 2026-08-11, where a control relaunch resumed a run whose first 60 iterations came from
# the pre-optimizer-fix code -- exactly the range being measured.
SUFFIX=${SUFFIX:-_v2}

if [[ $# -ge 1 ]]; then
    P1="$1"
else
    P1=$(ls -dt "$HERE"/outputs/*/*/maddpg_dispersion_mlp__* 2>/dev/null | head -1) \
        || { echo "No phase-1 folder found under $HERE/outputs"; exit 1; }
fi
echo "Phase 1 folder: $P1"
echo

# --- verify every checkpoint we need exists before touching anything -----------------
missing=0
for f in "${SWITCH_FRAMES[@]}" "${CONTROL_FRAMES[@]}"; do
    if [[ ! -f "$P1/checkpoints/checkpoint_$f.pt" ]]; then
        echo "MISSING: checkpoint_$f.pt"; missing=1
    fi
done
if [[ $missing -ne 0 ]]; then
    echo
    echo "Phase 1 has not reached every switch point yet. Available:"
    ls -1 "$P1/checkpoints/" 2>/dev/null || echo "  (none)"
    exit 1
fi

# --- split each switch point into its own branch -------------------------------------
for f in "${SWITCH_FRAMES[@]}"; do
    name="maddpg_dispersion_split_$f$SUFFIX"
    if [[ -d "$BRANCHES/$name" ]]; then
        echo "== $name already exists, skipping"
        continue
    fi
    echo "== splitting checkpoint_$f.pt -> $name"
    $PY "$HERE/split_checkpoint.py" \
        --checkpoint "$P1/checkpoints/checkpoint_$f.pt" \
        --n-agents "$N_AGENTS" \
        --out-dir "$BRANCHES" \
        --name "$name"
    echo
done

# --- stage the control arms: the ORIGINAL (unsplit) checkpoints, each in its own folder
for f in "${CONTROL_FRAMES[@]}"; do
    ctrl="$BRANCHES/maddpg_dispersion_shared_$f$SUFFIX"
    if [[ -d "$ctrl" ]]; then
        echo "== $(basename "$ctrl") already staged, skipping"
        continue
    fi
    echo "== staging control arm (unsplit, keeps sharing) -> $(basename "$ctrl")"
    mkdir -p "$ctrl/checkpoints"
    cp "$P1/checkpoints/checkpoint_$f.pt" "$ctrl/checkpoints/"
done

echo
echo "Branches ready:"
ls -1d "$BRANCHES"/*/ 2>/dev/null
