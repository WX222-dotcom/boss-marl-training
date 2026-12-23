#!/bin/bash -l
#SBATCH --job-name=disp_bo4
#SBATCH --partition=a100-4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-3
#SBATCH --output=dispersion_bo4_%A_%a_20261112.log

# BO-vs-grid reviewer experiment: full BO campaign (3 initial + 5 EI = 8 evals, [600K, 8.4M]),
# one campaign per new seed. Matches the seed-0 campaign's protocol exactly. Sequential by
# nature (EI depends on prior results), so one 24h job per seed; phase-1 cache is live.
SEEDS=(1263490991 1524067796 566258366 1232735331)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
sleep $((SLURM_ARRAY_TASK_ID * 30))
echo "host=$(hostname) seed=${SEED} job=${SLURM_JOB_ID}"; nvidia-smi -L
$PY bo_split_point_dispersion.py --low 600_000 --high 8_400_000 --n-initial 3 --n-bo 5 --seed ${SEED} \
    --out gradps_results/dispersion_bo_seed${SEED}_20261112.json \
    --branches-dir outputs/branches_bo_dispersion_seed${SEED}_20261112
