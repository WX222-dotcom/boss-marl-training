#!/bin/bash
# 4-seed campaign, allocation 1 part A: BOSS (new seed 1739565901) then DiCo snd=6 (new seed 1800812433).
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
echo "=== BOSS seed=1739565901 start $(date) ==="
$PY rerun_seed_dispersion_20261109.py > dispersion_boss_seed1739565901_20261109.log 2>&1
echo "=== BOSS exit=$? $(date) ==="
echo "=== DiCo seed=1800812433 start $(date) ==="
$PY run_dispersion_maddpg.py model.desired_snd=6 seed=1800812433 > dico_dispersion_snd6_seed1800812433_20261109.log 2>&1
echo "=== DiCo exit=$? $(date) ==="
