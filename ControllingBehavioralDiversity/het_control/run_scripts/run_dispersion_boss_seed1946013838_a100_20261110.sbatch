#!/bin/bash -l
#SBATCH --job-name=disp_boss
#SBATCH --partition=a100-4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=dispersion_boss_%j_seed1946013838_20261110.log

# 2 new random seeds for BOSS (dispersion, switch=2,586,000). Existing: 0, 1358244718, 2079420767, 1739565901.
SEED=1946013838
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
echo "host=$(hostname) seed=${SEED} job=${SLURM_JOB_ID}"; nvidia-smi -L
$PY rerun_seed_dispersion_20261110.py ${SEED}
