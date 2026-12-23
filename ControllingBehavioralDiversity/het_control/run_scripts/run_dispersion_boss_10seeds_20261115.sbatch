#!/bin/bash -l
#SBATCH --job-name=disp_boss10
#SBATCH --partition=a100-4,a100-8,v100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --array=0-9
#SBATCH --output=dispersion_boss10_%A_%a_20261115.log

# 10 NEW random seeds for BOSS (dispersion, switch=2,586,000, 12.24M frames, wandb on as in earlier BOSS seed reruns).
# Drawn 2026-11-15 from SystemRandom, checked disjoint from every seed already used on dispersion (any method).
SEEDS=(1385229887 1808162287 2132350939 2065970943 148918503 1347151106 156580715 186785312 1628541235 1529708250)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
sleep $((SLURM_ARRAY_TASK_ID * 30))   # avoid same-second hydra dir collision
echo "host=$(hostname) seed=${SEED} job=${SLURM_JOB_ID}"; nvidia-smi -L
$PY rerun_seed_dispersion_20261110.py ${SEED}
