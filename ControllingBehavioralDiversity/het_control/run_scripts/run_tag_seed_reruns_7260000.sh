#!/bin/bash
set -e
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
for SEED in 279491636 2103930923; do
  echo "=== seed=$SEED starting $(date) ==="
  $PY bo_split_point_tag.py --seed $SEED --eval-points 7_260_000 \
      --out gradps_results/tag_seed_rerun_7260000_seed${SEED}_20260925.json \
      --branches-dir outputs/branches_seed_rerun_tag_20260925 \
      > tag_seed_rerun_7260000_seed${SEED}_20260925.log 2>&1
  echo "=== seed=$SEED done $(date) ==="
done
