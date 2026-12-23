#!/bin/bash
set -e
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
for SEED in 118121262 1853109952; do
  echo "=== seed=$SEED starting $(date) ==="
  $PY run_navigation_ippo.py model.desired_snd=1.2 seed=$SEED experiment.max_n_frames=8_000_000 \
      > navigation_dico_snd1.2_seed${SEED}_20260925.log 2>&1
  echo "=== seed=$SEED done $(date) ==="
done
