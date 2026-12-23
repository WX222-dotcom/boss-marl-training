#!/bin/bash -l
#SBATCH --job-name=tagf_bo
#SBATCH --partition=a100-4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=tag_freeze3M_bo_%A_20261113.log
# BOSS switch-point BO (seed 0), simple_tag/IPPO, prey frozen after 3M. Same protocol as the
# 2026-09-21 campaign (12M budget, [60K, 10.8M], 3 initial + 5 EI) except the freeze.
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
echo "host=$(hostname) job=${SLURM_JOB_ID}"; nvidia-smi -L
$PY bo_split_point_tag.py --prey-freeze-after 3_000_000 --low 60_000 --high 10_800_000 \
    --n-initial 3 --n-bo 5 \
    --out gradps_results/tag_freeze3M_bo_20261113.json \
    --branches-dir outputs/branches_bo_tag_freeze3M_20261113
