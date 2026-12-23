"""One navigation/IPPO FuPS or NoPS run (one arm, one seed), for SLURM array tasks.
Reuses navigation_baseline_extremes.run_extreme so the protocol (config, per-baseline
budget, last-5-iter mean metric) is identical to the 2026-11-07 campaign.
Usage: python navigation_baseline_one_20261110.py {FuPS|NoPS} SEED
"""
import json, sys
from pathlib import Path
import navigation_baseline_extremes as nb

arm, seed = sys.argv[1], int(sys.argv[2])
share, budget = {"FuPS": (True, nb.FUPS_BUDGET), "NoPS": (False, nb.NOPS_BUDGET)}[arm]
out = nb.HERE / "gradps_results" / f"navigation_baseline_{arm}_{seed}_20261110.json"
r = nb.run_extreme(arm, share, seed, budget)
out.write_text(json.dumps([r], indent=2))
print(f"[baseline] {arm} seed={seed} final_return={r['final_return']:.4f} -> {out}", flush=True)
