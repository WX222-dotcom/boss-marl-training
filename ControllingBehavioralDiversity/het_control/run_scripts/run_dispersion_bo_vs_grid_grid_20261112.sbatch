#!/bin/bash -l
#SBATCH --job-name=disp_grid4
#SBATCH --partition=v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-31
#SBATCH --output=dispersion_grid4_%A_%a_20261112.log

# Grid arm for the 4 new seeds: task id = seed_index*8 + grid_index (8-point grid over
# [600K, 8.4M], see bo_split_point_dispersion_grid.py). Seed 0 grid is run separately.
SEEDS=(1263490991 1524067796 566258366 1232735331)
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID / 8))]}
IDX=$((SLURM_ARRAY_TASK_ID % 8))
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
sleep $((IDX * 20))   # avoid same-second experiment-dir collision
echo "host=$(hostname) seed=${SEED} idx=${IDX} job=${SLURM_JOB_ID}"; nvidia-smi -L
$PY bo_split_point_dispersion_grid.py --index ${IDX} --seed ${SEED} \
    --out-dir gradps_results/dispersion_grid_seed${SEED}_20261112 \
    --branches-dir outputs/branches_grid_dispersion_seed${SEED}_20261112/idx${IDX}
