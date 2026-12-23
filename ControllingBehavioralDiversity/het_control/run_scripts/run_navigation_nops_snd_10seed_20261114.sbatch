#!/bin/bash -l
#SBATCH --job-name=nav_nops_snd
#SBATCH --partition=v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-9
#SBATCH --output=navigation_%x_%A_%a_20261114.log
# Navigation/IPPO NoPS (never shared, 10.02M budget) with SND logged at each evaluation.
# Same 10 seeds as the BOSS SND run (job 7099751) so the two can be paired. wandb on.
SEEDS=(1641584676 1636751290 729152244 1434345779 1685995987 159788967 455576618 345151451 1121453046 1892897107)
T=$SLURM_ARRAY_TASK_ID
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
sleep $((T * 20))
echo "host=$(hostname) task=$T seed=${SEEDS[$T]} job=${SLURM_JOB_ID}"; nvidia-smi -L
$PY navigation_nops_snd_20261114.py ${SEEDS[$T]}
