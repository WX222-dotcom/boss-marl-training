"""Navigation/IPPO NoPS (never shared, stock Mlp) with SND logged at every evaluation via
PlainMlpSndCallback, one seed per call, for SLURM array tasks. Protocol identical to
navigation_baseline_extremes.run_extreme (NoPS budget 10.02M, no checkpoints, wandb on by default)
plus the callback. Result JSON includes `snd_history` = [[frames, snd], ...].
Usage: python navigation_nops_snd_20261114.py SEED     (NOPS_SMOKE=1 -> CPU, 240K frames, no wandb)
"""
import json, os, sys, time
import numpy as np
import bo_split_point_navigation as bo
import navigation_baseline_extremes as nb
from het_control.callback import PlainMlpSndCallback

seed = int(sys.argv[1])
smoke = os.environ.get("NOPS_SMOKE") == "1"
budget = 240_000 if smoke else nb.NOPS_BUDGET
overrides = [
    "experiment.share_policy_params=False", "experiment.restore_file=null",
    f"experiment.max_n_frames={budget}", "experiment.checkpoint_interval=0", f"seed={seed}",
]
if smoke:
    overrides += ["experiment.sampling_device=cpu", "experiment.train_device=cpu",
                  "experiment.loggers=[]", "experiment.create_json=True",
                  "experiment.evaluation_episodes=2"]
t0 = time.time()
tracker = bo.ReturnTrackerCallback()
snd_cb = PlainMlpSndCallback()
exp = bo.build_experiment(overrides, callbacks=[tracker, snd_cb])
exp.run()
final = float(np.mean(tracker.history[-bo.TRAIL_ITERS:]))
out = nb.HERE / "gradps_results" / f"navigation_nops_snd_{'smoke_' if smoke else ''}{seed}_20261114.json"
out.write_text(json.dumps([{
    "name": "NoPS", "share_policy_params": False, "seed": seed, "total_budget": budget,
    "final_return": final, "total_frames": exp.total_frames, "wall_seconds": time.time() - t0,
    "return_history": tracker.history, "snd_history": snd_cb.history}], indent=2))
print(f"[nops_snd] seed={seed} final_return={final:.4f} n_snd={len(snd_cb.history)} -> {out}", flush=True)
