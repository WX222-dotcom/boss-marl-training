#!/bin/bash -l
#SBATCH --job-name=nav_rand2
#SBATCH --partition=a100-4,a100-8,msigpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=12-39
#SBATCH --output=navigation_random_a100_%A_%a_20261114.log

# Random-search arm, 5 seeds x 8 uniform-random points: task id = seed_index*8 + point_index.
SEEDS=(0 18129145 1054189133 2041512140 907734981)
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID / 8))]}
IDX=$((SLURM_ARRAY_TASK_ID % 8))
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
sleep $((IDX * 20))
echo "host=$(hostname) seed=${SEED} idx=${IDX} job=${SLURM_JOB_ID}"; nvidia-smi -L
$PY bo_split_point_navigation_random.py --index ${IDX} --seed ${SEED} \
    --out-dir gradps_results/navigation_random_seed${SEED}_20261114 \
    --branches-dir outputs/branches_random_navigation_seed${SEED}_20261114/idx${IDX}
