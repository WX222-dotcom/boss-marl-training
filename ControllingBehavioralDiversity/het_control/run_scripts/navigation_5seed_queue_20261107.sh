#!/bin/bash
set -e
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts

echo "=== [queue] waiting for in-flight BOSS seed job (by process name) $(date) ==="
while pgrep -f "rerun_seed_navigation.py" > /dev/null; do sleep 15; done
echo "=== [queue] BOSS seed job finished $(date) ==="

echo "=== [queue] starting FuPS/NoPS extra seeds $(date) ==="
$PY navigation_baseline_extremes.py > navigation_baseline_extremes_20261107.log 2>&1
echo "=== [queue] FuPS/NoPS extra seeds done $(date) ==="

echo "=== [queue] starting DiCo extra 2 seeds $(date) ==="
bash run_navigation_dico_snd1.2_seeds_extra2.sh > navigation_dico_snd1.2_seeds_extra2_driver_20261107.log 2>&1
echo "=== [queue] DiCo extra 2 seeds done $(date) ==="

echo "=== [queue] ALL TASKS COMPLETE $(date) ==="
