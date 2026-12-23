#!/bin/bash
# After the DiCo prey run (seed 0, freeze@3M, prey unsquashed) ends: extract the slim prey file and
# verify it loads identically into the stock and DiCo runners.
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts || exit 1
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
S=/tmp/claude-82856/-users-6-xingx023-projects-v3/57be7b0b-fb6c-40eb-a2df-9b6888079c63/scratchpad
exec >> finish_dico_prey_20261117.log 2>&1
while pgrep -f "simple_tag_prey_unsquashed=True" > /dev/null; do sleep 30; done
if ! grep -a -q "Traceback" tag_dico_prey_seed0_20261117.log; then
  D=$(ls -dt outputs/2026-11-17/*/ippo_simple_tag_hetcontrolmlpempirical__* | head -1)
  CKPT=$(ls $D/checkpoints/checkpoint_3600000.pt 2>/dev/null)
  echo "run dir: $D  ckpt: $CKPT"
  [ -z "$CKPT" ] && { echo "no 3.6M checkpoint found"; exit 2; }
  $PY -W ignore make_prey_file.py --ckpt $PWD/$CKPT --out $PWD/common_prey/prey_dico_seed0_freeze3M_unsquashed.pt \
      --source "DiCo desired_snd=0.6 seed 0, prey frozen @3M, trained unsquashed (simple_tag_prey_unsquashed=True)" --unsquashed
  F=$PWD/common_prey/prey_dico_seed0_freeze3M_unsquashed.pt
  COMMON="experiment.sampling_device=cpu experiment.train_device=cpu experiment.loggers=[] experiment.create_json=False simple_tag_prey_ckpt=$F"
  PYTHONPATH=. $PY $S/eq.py stock -cp $PWD/../conf $COMMON experiment.share_policy_params=True hydra.run.dir=/tmp/claude-82856/h11 2>&1 | grep -E "PROBED|rror"
  PYTHONPATH=. $PY $S/eq.py dico  -cp $PWD/../conf $COMMON model.desired_snd=0.6 hydra.run.dir=/tmp/claude-82856/h12 2>&1 | grep -E "PROBED|rror"
  $PY -W ignore -c "
import torch
a=torch.load('$S/out_stock.pt'); b=torch.load('$S/out_dico.pt')
print('EQUIV hash', a['hash'], b['hash'], 'max diff action/loc/scale', [(a[k]-b[k]).abs().max().item() for k in ('agents/action','agents/loc','agents/scale')])"
else echo "DiCo prey run had a Traceback; not extracting"; fi
echo "[done] $(date)"
