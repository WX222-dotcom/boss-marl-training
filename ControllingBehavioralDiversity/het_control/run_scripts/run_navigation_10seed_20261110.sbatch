#!/bin/bash -l
#SBATCH --job-name=nav10
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-6
#SBATCH --output=navigation_%x_%A_%a_20261110.log

# Navigation/IPPO top-up to 10 seeds per method (DiCo excluded).
#   tasks 0-4 : BOSS (split @60K, 8M budget)  5 new seeds -> BOSS 10
#   task  5   : FuPS (12M)                    seed[0]     -> FuPS 10
#   task  6   : NoPS (10.02M)                 seed[0]     -> NoPS 10
SEEDS=(1949915548 1718374922 671859555 1619939567 1884520155)
T=$SLURM_ARRAY_TASK_ID
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
sleep $((T * 20))
echo "host=$(hostname) task=$T job=${SLURM_JOB_ID}"; nvidia-smi -L
if   [ $T -le 4 ]; then echo "BOSS seed=${SEEDS[$T]}"; $PY rerun_seed_navigation_20261110.py ${SEEDS[$T]}
elif [ $T -eq 5 ]; then echo "FuPS seed=${SEEDS[0]}"; $PY navigation_baseline_one_20261110.py FuPS ${SEEDS[0]}
else                    echo "NoPS seed=${SEEDS[0]}"; $PY navigation_baseline_one_20261110.py NoPS ${SEEDS[0]}; fi
