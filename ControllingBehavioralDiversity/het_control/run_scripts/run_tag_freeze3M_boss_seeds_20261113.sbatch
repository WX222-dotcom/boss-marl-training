#!/bin/bash -l
#SBATCH --job-name=tagf_boss
#SBATCH --partition=v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --array=0-9
#SBATCH --output=tag_freeze3M_boss_%A_%a_20261113.log
# BOSS at the BO-chosen switch point (best entry of the frozen-prey BO JSON), 10 more seeds
# -> 11 total with the BO's own seed 0. Submitted with --dependency=afterok:<BO job>.
SEEDS=(1652928404 1115338028 424242 1357911 2468101 987654321 55555 31415926 271828183 1234567)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
SWITCH=$($PY -c "import json;r=json.load(open('gradps_results/tag_freeze3M_bo_20261113.json'));print(max(r,key=lambda x:x['final_return'])['switch_frame'])")
sleep $((SLURM_ARRAY_TASK_ID * 20))
echo "host=$(hostname) switch=${SWITCH} seed=${SEED} job=${SLURM_JOB_ID}"; nvidia-smi -L
$PY bo_split_point_tag.py --prey-freeze-after 3_000_000 --seed ${SEED} --eval-points ${SWITCH} \
    --out gradps_results/tag_freeze3M_boss_${SWITCH}_seed${SEED}_20261113.json \
    --branches-dir outputs/branches_boss_tag_freeze3M_20261113
