#!/bin/bash
# Local (OnDemand L40S) version of run_tag_freeze3M_boss_seeds_20261113.sbatch; one seed per call.
SEED=$1
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
SWITCH=$($PY -c "import json;r=json.load(open('gradps_results/tag_freeze3M_bo_20261113.json'));print(max(r,key=lambda x:x['final_return'])['switch_frame'])")
echo "switch=${SWITCH} seed=${SEED}"
$PY bo_split_point_tag.py --prey-freeze-after 3_000_000 --seed ${SEED} --eval-points ${SWITCH} \
    --out gradps_results/tag_freeze3M_boss_${SWITCH}_seed${SEED}_20261113.json \
    --branches-dir outputs/branches_boss_tag_freeze3M_20261113
echo "=== boss seed=${SEED} exit=$? ==="
