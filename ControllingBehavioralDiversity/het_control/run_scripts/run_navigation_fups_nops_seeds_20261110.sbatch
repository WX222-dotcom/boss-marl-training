#!/bin/bash -l
#SBATCH --job-name=nav_fn
#SBATCH --partition=a100-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-7
#SBATCH --output=navigation_%x_%A_%a_20261110.log

# Navigation/IPPO FuPS (always shared) and NoPS (never shared), 4 more random seeds each.
# Tasks 0-3 = FuPS, 4-7 = NoPS; same 4 seeds in both arms. Budgets match each baseline's
# existing group (FuPS 12M, NoPS 10.02M -- pre-existing mismatch, see navigation_baseline_extremes.py).
SEEDS=(1878829831 1170317491 2073289093 1675692903)
if [ "$SLURM_ARRAY_TASK_ID" -lt 4 ]; then ARM=FuPS; else ARM=NoPS; fi
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 4))]}
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
sleep $((SLURM_ARRAY_TASK_ID * 20))
echo "host=$(hostname) arm=${ARM} seed=${SEED} job=${SLURM_JOB_ID}"; nvidia-smi -L
$PY navigation_baseline_one_20261110.py ${ARM} ${SEED}
