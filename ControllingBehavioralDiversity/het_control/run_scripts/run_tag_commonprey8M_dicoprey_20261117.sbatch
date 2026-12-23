#!/bin/bash -l
#SBATCH --job-name=tagcpD
#SBATCH --partition=v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-29
#SBATCH --requeue
#SBATCH --output=tag_commonprey8M_dicoprey_%A_%a_20261117.log
# simple_tag/IPPO with the COMMON FROZEN PREY (FixedPrey; DiCo freeze@3M prey, hash 47f30f634436dee8):
# FuPS (tasks 0-9), NoPS (10-19), DiCo desired_snd=0.6 (20-29); the same 10 random seeds per arm
# (paired). 7_980_000 frames = 133 iterations (the 8M budget rounded to whole 60_000-frame
# iterations; same budget as the common-prey BO). wandb + csv on, no checkpoints.
SEEDS=(405237538 286039997 549248104 1714963974 880086819 828413900 308068033 955853190 1289269038 1277861466)
ARM=$((SLURM_ARRAY_TASK_ID / 10)); SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 10))]}
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
CK=/users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts/common_prey/prey_dico_seed0_freeze3M_unsquashed.pt
COM="simple_tag_prey_ckpt=$CK seed=${SEED} experiment.max_n_frames=7_980_000 experiment.checkpoint_interval=0 experiment.render=False experiment.loggers=[wandb,csv]"
sleep $((SLURM_ARRAY_TASK_ID * 20))   # avoid same-second hydra output-dir collisions
case $ARM in
  0) NAME=FuPS; CMD="run_tag_split.py experiment.share_policy_params=True experiment.restore_file=null $COM" ;;
  1) NAME=NoPS; CMD="run_tag_split.py experiment.share_policy_params=False experiment.restore_file=null $COM" ;;
  2) NAME=DiCo; CMD="run_tag_ippo.py model.desired_snd=0.6 $COM" ;;
esac
echo "host=$(hostname) arm=${NAME} seed=${SEED} job=${SLURM_JOB_ID}"; nvidia-smi -L
$PY $CMD
echo "=== ${NAME} seed=${SEED} exit=$? ==="
