#!/bin/bash
set -e
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
for SEED in 1652928404 1115338028; do
  echo "=== seed=$SEED starting $(date) ==="
  $PY run_tag_ippo.py model.desired_snd=0.6 seed=$SEED \
      > tag_dico_snd0.6_seed${SEED}_20260926.log 2>&1
  echo "=== seed=$SEED done $(date) ==="
done
