#!/bin/bash
# Keep MAXLOCAL runs going on the local GPU by pulling the lowest-index PENDING task of array 7485660
# off the Slurm queue (scancel) and running the same sbatch script locally.
JOB=7485660; MAXLOCAL=4; SCRIPT=run_tag_commonprey8M_dicoprey_20261117.sbatch
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
while true; do
  PEND=$(squeue -r -h -j $JOB -t PENDING -o %K | sort -n | head -1)
  [ -z "$PEND" ] && { echo "$(date) no pending tasks left, exiting"; exit 0; }
  NLOC=$(pgrep -fc "bash -c sed -e .*$SCRIPT")
  if [ "$NLOC" -lt "$MAXLOCAL" ]; then
    echo "$(date) local=$NLOC -> moving task $PEND local"
    scancel ${JOB}_$PEND
    SLURM_ARRAY_TASK_ID=$PEND SLURM_ARRAY_JOB_ID=$JOB SLURM_JOB_ID=local$PEND \
    nohup setsid bash -c "sed -e '/^#SBATCH/d' $SCRIPT | bash -l" \
      > tag_commonprey8M_dicoprey_${JOB}_${PEND}_local_20261117.log 2>&1 &
    sleep 60   # let the stagger sleep / startup register before re-counting
  else
    sleep 30
  fi
done
