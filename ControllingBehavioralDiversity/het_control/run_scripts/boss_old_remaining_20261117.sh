#!/bin/bash
# Remaining 4 BOSS seeds on the OLD NoPS prey (hash 976cb97c), switch 240000, 2 in parallel.
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts || exit 1
exec >> boss_old_remaining_20261117.log 2>&1
export PY=/users/6/xingx023/.conda/envs/dico2/bin/python
export CK=$PWD/outputs/2026-11-13/11-18-47/ippo_simple_tag_mlp__a6ed581f_26_11_13-11_18_48/checkpoints/checkpoint_12000000.pt
run_seed () { S=$1
  PYTHONPATH=. $PY bo_split_point_tag.py --prey-ckpt $CK --total-budget 7_980_000 --low 60_000 --high 4_500_000 --eval-points 240000 --seed $S \
    --out gradps_results/tag_commonprey_boss_seed${S}_20261117.json --branches-dir outputs/branches_tag_commonprey_boss_seed${S}_20261117 \
    > tag_commonprey_boss_seed${S}_20261117.log 2>&1
  echo "[old-boss] seed $S done exit=$? $(date)"; }
export -f run_seed
echo "[old-boss] start $(date)"
echo 308068033 955853190 1289269038 1277861466 | tr ' ' '\n' | xargs -P 2 -I{} bash -c "run_seed {}"
echo "[old-boss] ALL done $(date)"
