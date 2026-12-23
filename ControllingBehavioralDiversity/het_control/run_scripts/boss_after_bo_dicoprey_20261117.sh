#!/bin/bash
# Wait for the common-prey BO to finish, pick the best switch point, then run BOSS with the SAME
# 10 seeds as the FuPS/NoPS/DiCo batch (job 7461615), common NoPS prey, 7_980_000 frames, locally
# on this node's GPU (3 in parallel). Does NOTHING if the BO did not end with "[bo] DONE".
#   SKIPWAIT=1 DRYRUN=1 bash boss_after_bo_dicoprey_20261117.sh   -> selection + printed commands only
cd /users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts || exit 1
PY=/users/6/xingx023/.conda/envs/dico2/bin/python
BO_LOG=tag_commonprey_dicoprey_bo_20261117.log
BO_JSON=gradps_results/tag_commonprey_dicoprey_bo_20261117.json
CK=/users/6/xingx023/projects-v3/ControllingBehavioralDiversity/het_control/run_scripts/common_prey/prey_dico_seed0_freeze3M_unsquashed.pt
SEEDS="405237538 286039997 549248104 1714963974 880086819 828413900 308068033 955853190 1289269038 1277861466"
LOG=boss_after_bo_dicoprey_20261117.log
exec >> $LOG 2>&1
echo "[watch] started $(date)"

if [ -z "$SKIPWAIT" ]; then
  while pgrep -f "bo_split_point_tag.py --prey-ckpt" > /dev/null; do sleep 60; done
fi
echo "[watch] BO process gone $(date)"
if [ -z "$SKIPWAIT" ] && ! grep -a -q "^\[bo\] DONE" $BO_LOG; then
  echo "[watch] BO did NOT finish cleanly (no '[bo] DONE' line): not launching BOSS. Inspect $BO_LOG"
  exit 2
fi

SW=$($PY - <<EOF
import json
r=json.load(open("$BO_JSON"))
for x in sorted(r,key=lambda x:x["switch_frame"]): print("[watch]  switch",x["switch_frame"],"return",round(x["final_return"],4),file=__import__("sys").stderr)
b=max(r,key=lambda x:x["final_return"]); print(b["switch_frame"])
EOF
)
echo "[watch] n_evals=$($PY -c "import json;print(len(json.load(open('$BO_JSON'))))") best switch=$SW"
[ -z "$SW" ] && { echo "[watch] no best switch found"; exit 3; }

run_seed () {
  S=$1; SW=$2
  PYTHONPATH=. $PY bo_split_point_tag.py --prey-ckpt $CK --total-budget 7_980_000 \
    --low 60_000 --high 4_500_000 --eval-points $SW --seed $S \
    --out gradps_results/tag_commonprey_dicoprey_boss_seed${S}_20261117.json \
    --branches-dir outputs/branches_tag_commonprey_dicoprey_boss_seed${S}_20261117 \
    > tag_commonprey_dicoprey_boss_seed${S}_20261117.log 2>&1
  echo "[watch] BOSS seed $S done exit=$? $(date)"
}
export -f run_seed; export PY CK
if [ -n "$DRYRUN" ]; then
  for S in $SEEDS; do echo "[watch] DRYRUN would run: bo_split_point_tag.py --eval-points $SW --seed $S"; done; exit 0
fi
echo $SEEDS | tr ' ' '\n' | xargs -P 3 -I{} bash -c "run_seed {} $SW"
echo "[watch] ALL BOSS seeds finished $(date)"
