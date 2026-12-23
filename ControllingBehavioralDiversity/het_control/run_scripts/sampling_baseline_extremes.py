"""FuPS / NoPS baseline extremes for sampling/IDDPG, to bookend the switch-point BO
campaign (gradps_results/sampling_bo_results_20260922.json: best switch_frame=882,000 ->
final_return=2.3260) the same way dispersion_baseline_extremes.md bookended dispersion's
BO campaign. See boss_fups_nops_naming.md for terminology: BOSS = the switch-point method,
FuPS = full parameter sharing (share_policy_params=True for the whole budget, no split),
NoPS = no parameter sharing (share_policy_params=False from frame 0).

Matched to the BO campaign for comparability: sampling_iddpg_split_config,
TOTAL_BUDGET=4,800,000 frames (800 iterations), seed=0, wandb ON (build_experiment's
config already defaults to loggers:[wandb] -- see sampling_split_experiments.md, the
loggers=[]/create_json=False overrides were dropped project-wide for this campaign).
Run order: FuPS first, then NoPS, sequentially, to avoid GPU-sharing slowdown (same
precedent as the dispersion baseline-extremes run).

Needs the sampling-specific GPU fix before launch (libtorch_cuda_linalg.so dlopen
failure, see sampling_split_experiments.md):
    TORCH_LIB=$(python -c "import torch,os; print(os.path.join(os.path.dirname(torch.__file__),'lib'))")
    LD_LIBRARY_PATH="$TORCH_LIB:$LD_LIBRARY_PATH" python sampling_baseline_extremes.py

Usage:
    python sampling_baseline_extremes.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import bo_split_point_sampling as bo

HERE = Path(__file__).resolve().parent
SEED = 0  # matches the BO campaign's seed, for direct comparability
OUT = HERE / "gradps_results" / "sampling_baseline_extremes_20260926.json"


def run_extreme(name: str, share_policy_params: bool, seed: int, total_budget: int):
    t0 = time.time()
    print(f"[baseline] === {name} (share_policy_params={share_policy_params}) ===", flush=True)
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
        f"[baseline] {name} COMPLETE: final_return(avg last {bo.TRAIL_ITERS})="
        f"{final_return:.4f} total_frames={exp.total_frames} wall={dt:.0f}s",
        flush=True,
    )
    return {
        "name": name,
        "share_policy_params": share_policy_params,
        "seed": seed,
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
        done = {r["name"] for r in results}
        print(f"[baseline] resuming, already have {sorted(done)}", flush=True)
    else:
        done = set()

    for name, share in [("FuPS", True), ("NoPS", False)]:
        if name in done:
            print(f"[baseline] {name} already done, skipping", flush=True)
            continue
        r = run_extreme(name, share, SEED, bo.TOTAL_BUDGET)
        results.append(r)
        OUT.write_text(json.dumps(results, indent=2))

    print(f"\n[baseline] ALL DONE. Results written to {OUT}")
    for r in results:
        print(f"  {r['name']}: final_return={r['final_return']:.4f}")


if __name__ == "__main__":
    main()
