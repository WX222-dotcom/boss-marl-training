#!/bin/bash -l
#SBATCH --job-name=tagf_dico
#SBATCH --partition=v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --array=0-6
#SBATCH --output=tag_freeze3M_dico_%A_%a_20261113.log
# DiCo (desired_snd=0.6) simple_tag, prey frozen after 3M, 12M frames. 7 NEW seeds; seeds 0,
# 1652928404, 1115338028 reuse the existing frozen runs (2026-09-10 / 09-26).
SEEDS=(424242 1357911 2468101 987654321 55555 31415926 271828183)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
sleep $((SLURM_ARRAY_TASK_ID * 20))
echo "host=$(hostname) seed=${SEED} job=${SLURM_JOB_ID}"; nvidia-smi -L
$PY run_tag_ippo.py model.desired_snd=0.6 simple_tag_freeze_policy=True \
    simple_tag_freeze_policy_after_frames=3_000_000 seed=${SEED}
echo "=== dico seed=${SEED} exit=$? ==="
