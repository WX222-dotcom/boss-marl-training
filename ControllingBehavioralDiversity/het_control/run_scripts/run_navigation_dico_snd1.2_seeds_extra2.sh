#!/bin/bash
set -e
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
# 2 extra seeds to bring DiCo (desired_snd=1.2) from 3 to 5 seeds, same protocol as
# run_navigation_dico_snd1.2_seeds.sh's existing 3 (118121262, 1737553914, 1853109952).
for SEED in 727088138 988769342; do
  echo "=== seed=$SEED starting $(date) ==="
  $PY run_navigation_ippo.py model.desired_snd=1.2 seed=$SEED experiment.max_n_frames=8_000_000 \
      > navigation_dico_snd1.2_seed${SEED}_20261107.log 2>&1
  echo "=== seed=$SEED done $(date) ==="
done
