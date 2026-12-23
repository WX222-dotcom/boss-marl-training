#!/bin/bash -l
#SBATCH --job-name=disp_fn
#SBATCH --partition=a100-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=14:00:00
#SBATCH --array=0-7
#SBATCH --output=dispersion_%x_%A_%a_20261111.log

# Dispersion/MADDPG FuPS (always shared) and NoPS (never shared), 4 new random seeds each (2026-11-11 batch: to bring FuPS/NoPS to 10 seeds).
# Tasks 0-3 = FuPS seeds[0..3]; tasks 4-7 = NoPS seeds[0..3]. Same 4 seeds in both arms (paired).
# Existing seed for both arms: 0. Same protocol as run_baseline_dispersion_extremes.sh:
# 12_240_000 frames, checkpoint_interval 0 (no checkpoints), wandb on.
SEEDS=(567200918 1614105764 707832491 1199674213)
ARM=$((SLURM_ARRAY_TASK_ID / 4))
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 4))]}
if [ "$ARM" -eq 0 ]; then SHARE=True; NAME=FuPS; else SHARE=False; NAME=NoPS; fi

PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
sleep $((SLURM_ARRAY_TASK_ID * 20))   # avoid same-second hydra output-dir collisions
echo "host=$(hostname) arm=${NAME} share_policy_params=${SHARE} seed=${SEED} job=${SLURM_JOB_ID}"; nvidia-smi -L
$PY run_split.py --config-name=dispersion_maddpg_split_config \
    experiment.share_policy_params=${SHARE} \
    experiment.restore_file=null \
    experiment.max_n_frames=12_240_000 \
    experiment.checkpoint_interval=0 \
    seed=${SEED}
echo "=== ${NAME} seed=${SEED} exit=$? ==="
