#!/bin/bash -l
#SBATCH --job-name=nav_bo4
#SBATCH --partition=v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-3
#SBATCH --output=navigation_bo4_%A_%a_20261112.log

# BO-vs-grid reviewer experiment, navigation/IPPO: full BO campaign (3 initial + 5 EI = 8
# evals, [60K, 8.4M]) per new seed. Same protocol as navigation_bo_results_20260915.json.
SEEDS=(18129145 1054189133 2041512140 907734981)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
sleep $((SLURM_ARRAY_TASK_ID * 30))
echo "host=$(hostname) seed=${SEED} job=${SLURM_JOB_ID}"; nvidia-smi -L
$PY bo_split_point_navigation.py --low 60_000 --high 8_400_000 --n-initial 3 --n-bo 5 --seed ${SEED} \
    --out gradps_results/navigation_bo_seed${SEED}_20261112.json \
    --branches-dir outputs/branches_bo_navigation_seed${SEED}_20261112
