#!/bin/bash
# Local-GPU arm: seeds 2041512140 (task ids 24-31) and 907734981 (32-39), 4 runs concurrently.
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts

run() {
  SEEDS=(0 18129145 1054189133 2041512140 907734981)
  t=$1; SEED=${SEEDS[$((t / 8))]}; IDX=$((t % 8))
  $PY bo_split_point_navigation_random.py --index $IDX --seed $SEED \
    --out-dir gradps_results/navigation_random_seed${SEED}_20261114 \
    --branches-dir outputs/branches_random_navigation_seed${SEED}_20261114/idx${IDX} \
    > navigation_random_local_${SEED}_idx${IDX}_20261114.log 2>&1
}
export -f run; export PY
seq 24 39 | xargs -P 4 -I{} bash -c 'run {}'
