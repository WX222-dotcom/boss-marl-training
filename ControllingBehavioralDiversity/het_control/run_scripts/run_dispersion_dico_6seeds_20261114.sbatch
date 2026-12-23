#!/bin/bash -l
#SBATCH --job-name=dico_disp6
#SBATCH --partition=a100-4,a100-8,msigpu,v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-5
#SBATCH --output=dispersion_dico6_%A_%a_20261114.log

# DiCo desired_snd=6 on dispersion, 12.24M frames. Same 6 seeds as disp10 tasks 16-21
# (831306224 697187944 1240794067 177451775 847823021 2005704770), which timed out at 16h,
# so every DiCo seed pairs with a BOSS/FuPS/NoPS seed. 24h limit; checkpoint every
# 2_040_000 frames for resumability (restore needs patch_optimizer_state.py first).
SEEDS=(831306224 697187944 1240794067 177451775 847823021 2005704770)
T=$SLURM_ARRAY_TASK_ID
S=${SEEDS[$T]}
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
sleep $((T * 20))
echo "host=$(hostname) method=DiCo seed=${S} job=${SLURM_JOB_ID}"; nvidia-smi -L
$PY run_dispersion_maddpg.py model.desired_snd=6 seed=${S} experiment.checkpoint_interval=2_040_000
