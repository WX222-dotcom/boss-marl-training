"""FuPS / NoPS extra seeds for navigation/IPPO, to bring both baselines up to 5 seeds
each for the reviewer's >=5-seeds-per-case requirement (2026-11-07). Matches the pattern
of sampling_baseline_extremes.py, but navigation's existing seed-0 runs for FuPS and NoPS
were NOT run at the same budget as each other (a pre-existing mismatch, not introduced
here -- see plot_navigation_shared_split_dico.py's docstring):
  - FuPS existing seed 0: wandb run ippo_navigation_mlp__4429cedb_26_09_12-00_18_12,
    max_n_frames=12,000,000 (matches bo_split_point_navigation.TOTAL_BUDGET).
  - NoPS existing seed 0: wandb run ippo_navigation_mlp__efa2a43c_25_12_07-23_07_08,
    max_n_frames=10,020,000 (the older pre-20%-bump convention, 167 iterations).

New seeds here match EACH baseline's own existing seed-0 budget (not each other), so
the 5-seed group for each baseline is internally apples-to-apples. The cross-baseline
budget mismatch between FuPS and NoPS is unchanged/pre-existing and not fixed by this
script -- flag it if this becomes load-bearing for a direct FuPS-vs-NoPS frame-for-frame
comparison.

Both use navigation_ippo_split_config (stock layers/mlp policy, share_policy_params
controls FuPS/NoPS), share_policy_params=True for FuPS, False for NoPS, no split/restore
ever (restore_file=null the whole run). Reuses bo_split_point_navigation's
build_experiment/ReturnTrackerCallback like rerun_seed_navigation.py and
sampling_baseline_extremes.py do.

Usage:
    python navigation_baseline_extremes.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import bo_split_point_navigation as bo

HERE = Path(__file__).resolve().parent

FUPS_BUDGET = 12_000_000  # matches FuPS's existing seed-0 run
NOPS_BUDGET = 10_020_000  # matches NoPS's existing seed-0 run (older convention)

FUPS_SEEDS = [1547025972, 2067498408, 348058545, 1100342362]  # drawn 2026-11-07
NOPS_SEEDS = [31867281, 913421326, 185950849, 1304565575]  # drawn 2026-11-07

OUT = HERE / "gradps_results" / "navigation_baseline_extremes_20261107.json"


def run_extreme(name: str, share_policy_params: bool, seed: int, total_budget: int):
    t0 = time.time()
    print(f"[baseline] === {name} seed={seed} (share_policy_params={share_policy_params}, "
          f"budget={total_budget}) ===", flush=True)
    overrides = [
        f"experiment.share_policy_params={share_policy_params}",
        "experiment.restore_file=null",
        f"experiment.max_n_frames={total_budget}",
        "experiment.checkpoint_interval=0",
        f"seed={seed}",
    ]
    tracker = bo.ReturnTrackerCallback()
    exp = bo.build_experiment(overrides, callbacks=[tracker])
    exp.run()
    tail = tracker.history[-bo.TRAIL_ITERS:]
    final_return = float(np.mean(tail))
    dt = time.time() - t0
    print(
        f"[baseline] {name} seed={seed} COMPLETE: final_return(avg last {bo.TRAIL_ITERS})="
        f"{final_return:.4f} total_frames={exp.total_frames} wall={dt:.0f}s",
        flush=True,
    )
    return {
        "name": name,
        "share_policy_params": share_policy_params,
        "seed": seed,
        "total_budget": total_budget,
        "final_return": final_return,
        "total_frames": exp.total_frames,
        "wall_seconds": dt,
        "return_history": tracker.history,
    }


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)

    results = []
    if OUT.exists():
        results = json.loads(OUT.read_text())
        done = {(r["name"], r["seed"]) for r in results}
        print(f"[baseline] resuming, already have {sorted(done)}", flush=True)
    else:
        done = set()

    jobs = (
        [("FuPS", True, s, FUPS_BUDGET) for s in FUPS_SEEDS]
        + [("NoPS", False, s, NOPS_BUDGET) for s in NOPS_SEEDS]
    )

    for name, share, seed, budget in jobs:
        if (name, seed) in done:
            print(f"[baseline] {name} seed={seed} already done, skipping", flush=True)
            continue
        r = run_extreme(name, share, seed, budget)
        results.append(r)
        OUT.write_text(json.dumps(results, indent=2))

    print(f"\n[baseline] ALL DONE. Results written to {OUT}")
    for r in results:
        print(f"  {r['name']} seed={r['seed']}: final_return={r['final_return']:.4f}")


if __name__ == "__main__":
    main()
