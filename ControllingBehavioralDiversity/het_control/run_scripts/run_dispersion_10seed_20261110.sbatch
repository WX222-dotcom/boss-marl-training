#!/bin/bash -l
#SBATCH --job-name=disp10
#SBATCH --partition=a100-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --array=0-21%12
#SBATCH --output=dispersion_%x_%A_%a_20261110.log

# Dispersion/MADDPG: bring every method to 10 seeds (BOSS to 12). 6 new random seeds, paired across methods.
#   tasks  0-5  : BOSS (split @2,586,000)        6 seeds -> BOSS total 12
#   tasks  6-10 : FuPS (always shared)           first 5 seeds -> FuPS total 10
#   tasks 11-15 : NoPS (never shared)            first 5 seeds -> NoPS total 10
#   tasks 16-21 : DiCo (desired_snd=6)           6 seeds -> DiCo total 10
# At most 12 tasks run at once (%12). wandb on (defaults). 12.24M frames everywhere.
SEEDS=(831306224 697187944 1240794067 177451775 847823021 2005704770)
T=$SLURM_ARRAY_TASK_ID
if   [ $T -le 5 ];  then M=BOSS; S=${SEEDS[$T]}
elif [ $T -le 10 ]; then M=FuPS; S=${SEEDS[$((T-6))]}
elif [ $T -le 15 ]; then M=NoPS; S=${SEEDS[$((T-11))]}
else                     M=DiCo; S=${SEEDS[$((T-16))]}; fi

PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
sleep $((T * 20))
echo "host=$(hostname) method=${M} seed=${S} job=${SLURM_JOB_ID}"; nvidia-smi -L
case $M in
  BOSS) $PY rerun_seed_dispersion_20261110.py ${S} ;;
  FuPS|NoPS)
    if [ $M = FuPS ]; then SH=True; else SH=False; fi
    $PY run_split.py --config-name=dispersion_maddpg_split_config \
        experiment.share_policy_params=${SH} experiment.restore_file=null \
        experiment.max_n_frames=12_240_000 experiment.checkpoint_interval=2_040_000 seed=${S} ;;
  DiCo) $PY run_dispersion_maddpg.py model.desired_snd=6 seed=${S} ;;
esac
