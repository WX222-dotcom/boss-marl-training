#!/bin/bash -l
#SBATCH --job-name=tagn_boss
#SBATCH --partition=v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --array=0-7
#SBATCH --output=tag_nofreeze_boss_%A_%a_20261113.log
# simple_tag/IPPO NO-FREEZE BOSS at the no-freeze BO optimum (7,260,000), 8 new seeds
# (+ existing 279491636, 2103930923 = 10; seed 0 excluded). No --prey-freeze-after.
SEEDS=(1652928404 1115338028 424242 1357911 2468101 987654321 55555 31415926)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
SWITCH=7260000
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
sleep $((SLURM_ARRAY_TASK_ID * 20))
echo "host=$(hostname) switch=${SWITCH} seed=${SEED} job=${SLURM_JOB_ID}"; nvidia-smi -L
$PY bo_split_point_tag.py --seed ${SEED} --eval-points ${SWITCH} \
    --out gradps_results/tag_nofreeze_boss_${SWITCH}_seed${SEED}_20261113.json \
    --branches-dir outputs/branches_boss_tag_nofreeze_20261113
echo "=== boss seed=${SEED} exit=$? ==="
