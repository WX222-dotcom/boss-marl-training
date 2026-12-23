#!/bin/bash
# DiCo on simple_tag with the prey freeze OFF, desired_snd=0.6, 12M frames (config default).
# 10 seeds launched in parallel on one GPU. First 3 seeds pair with the existing frozen runs.
# Launches are staggered: hydra/BenchMARL name output dirs by timestamp, so simultaneous
# starts could collide.
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1   # 10 procs on 16 cpus: avoid oversubscription
SEEDS=(0 1652928404 1115338028 424242 1357911 2468101 987654321 55555 31415926 271828183)
for SEED in "${SEEDS[@]}"; do
  echo "=== seed=$SEED starting $(date) ==="
  $PY run_tag_ippo.py model.desired_snd=0.6 simple_tag_freeze_policy=False seed=$SEED \
      > tag_dico_snd0.6_nofreeze_seed${SEED}_20261110.log 2>&1 &
  sleep 20
done
wait
echo "=== all done $(date) ==="
