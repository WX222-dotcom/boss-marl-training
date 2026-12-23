#!/bin/bash -l
#SBATCH --job-name=disp_boss
#SBATCH --partition=v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-1
#SBATCH --output=dispersion_boss_%A_%a_20261110.log

# 2 new random seeds for BOSS (dispersion, switch=2,586,000). Existing: 0, 1358244718, 2079420767, 1739565901.
SEEDS=(551187437 1946013838)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
sleep $((SLURM_ARRAY_TASK_ID * 30))   # avoid same-second hydra dir collision
echo "host=$(hostname) seed=${SEED} job=${SLURM_JOB_ID}"; nvidia-smi -L
$PY rerun_seed_dispersion_20261110.py ${SEED}
