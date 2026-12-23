#!/bin/bash -l
#SBATCH --job-name=nav_grid4
#SBATCH --partition=v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-31
#SBATCH --output=navigation_grid4_%A_%a_20261112.log

# Linear-grid arm for the 4 new seeds: task id = seed_index*8 + linear_grid_index.
# Linear 8-pt grid over [60K, 8.4M] = 60K,1.26M,2.46M,3.66M,4.8M,6M,7.2M,8.4M. The driver
# indexes the sorted union of linear+log grids, so map linear index -> union index here.
SEEDS=(18129145 1054189133 2041512140 907734981)
UNION_IDX=(0 5 7 8 10 11 12 13)
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID / 8))]}
LIN=$((SLURM_ARRAY_TASK_ID % 8))
IDX=${UNION_IDX[$LIN]}
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
sleep $((LIN * 20))
echo "host=$(hostname) seed=${SEED} linear_idx=${LIN} union_idx=${IDX} job=${SLURM_JOB_ID}"; nvidia-smi -L
$PY bo_split_point_navigation_grid.py --index ${IDX} --seed ${SEED} \
    --out-dir gradps_results/navigation_grid_seed${SEED}_20261112 \
    --branches-dir outputs/branches_grid_navigation_seed${SEED}_20261112/idx${IDX}
