#!/bin/bash -l
#SBATCH --job-name=dbo_driver
#SBATCH --partition=msismall
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=4-00:00:00
#SBATCH --output=/users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts/outputs/bo_multiseed_dispersion_20261115/driver_%j.log
# Multi-seed batch BO (q=2) driver; submits the GPU worker jobs itself. Restartable:
# resubmit this script with the same --root and it picks up where it left off.
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts
/users/6/xingx023/.conda/envs/dico2/bin/python -u bo_multiseed_driver_dispersion.py --root /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts/outputs/bo_multiseed_dispersion_20261115 --low 600000 --high 8400000 --n-initial 3 --n-bo 6 --q 2
