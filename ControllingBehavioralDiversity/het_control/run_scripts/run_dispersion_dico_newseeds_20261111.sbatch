#!/bin/bash -l
#SBATCH --job-name=dico_disp
#SBATCH --partition=a100-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-5
#SBATCH --output=dispersion_dico_newseeds_%A_%a_20261111.log

# Rerun of disp10 tasks 16-21 (DiCo desired_snd=6), which timed out at 16h with no checkpoints.
# Same 6 seeds, same config; only changes: 24h limit, 8 CPUs, and checkpoint_interval=2_040_000
# (multiple of 6_000 and divides 12_240_000, so the final checkpoint is written) for resumability.
# Restoring a DiCo checkpoint needs patch_optimizer_state.py first.
SEEDS=(994112816 1461002642 366655711 853372928 313463696 1035218546)
T=$SLURM_ARRAY_TASK_ID
S=${SEEDS[$T]}
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
sleep $((T * 20))
echo "host=$(hostname) method=DiCo seed=${S} job=${SLURM_JOB_ID}"; nvidia-smi -L
$PY run_dispersion_maddpg.py model.desired_snd=6 seed=${S} experiment.checkpoint_interval=2_040_000
