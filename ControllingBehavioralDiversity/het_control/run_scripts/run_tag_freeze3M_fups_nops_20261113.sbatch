#!/bin/bash -l
#SBATCH --job-name=tagf_fn
#SBATCH --partition=v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --array=0-19
#SBATCH --output=tag_freeze3M_fn_%A_%a_20261113.log
# simple_tag/IPPO FuPS (tasks 0-9) and NoPS (tasks 10-19), 10 seeds each (paired), prey frozen
# after 3M, 12M frames, wandb on.
SEEDS=(0 1652928404 1115338028 424242 1357911 2468101 987654321 55555 31415926 271828183)
ARM=$((SLURM_ARRAY_TASK_ID / 10)); SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 10))]}
if [ "$ARM" -eq 0 ]; then SHARE=True; NAME=FuPS; else SHARE=False; NAME=NoPS; fi
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
sleep $((SLURM_ARRAY_TASK_ID * 20))   # avoid same-second hydra output-dir collisions
echo "host=$(hostname) arm=${NAME} share=${SHARE} seed=${SEED} job=${SLURM_JOB_ID}"; nvidia-smi -L
$PY run_tag_split.py experiment.share_policy_params=${SHARE} experiment.restore_file=null \
    simple_tag_freeze_policy_after_frames=3_000_000 seed=${SEED}
echo "=== ${NAME} seed=${SEED} exit=$? ==="
