"""[2026-11-13 SND variant of rerun_seed_navigation_20261110.py: identical protocol, plus
PlainMlpSndCallback writing `snd_history` into the result JSON and wandb eval/<group>/snd.]

Noise-control reruns of the navigation/IPPO switch-point BO campaign's winning switch
point (see gradps_results/navigation_bo_results_20260915.json: switch_frame=60,000 ->
final_return=0.0304, best of 8 in campaign 3, seed 0 only -- essentially tied with
180,000/0.0303 and 480,000/0.0301, a broad plateau rather than a sharp peak, but 60,000 is
the single highest-scoring point and the one this rerun repeats). Runs the SAME evaluation
protocol as bo_split_point_navigation.py's evaluate_switch_point (phase 1 shared -> split
-> phase 2 unshared, fixed TOTAL_BUDGET=12,000,000, last-5-iter mean_return objective) at
two randomly-drawn seeds (SEEDS below, distinct from the existing seed=0 campaigns),
sequentially, to check whether 60,000 holds up across seeds rather than being a seed-0
artifact -- same motivation/pattern as dispersion's rerun_seed_dispersion.py.

TOTAL_BUDGET here is 8,000,000 (overshoots to 8,040,000, the next multiple of
FRAMES_PER_ITER=60,000), NOT the BO campaign's 12,000,000 -- user asked (2026-09-25) to
shrink the budget for these reruns to go faster, since the goal here is just a seed-
robustness check on the already-identified switch point, not a fresh search.

WANDB ON for this rerun (user request, 2026-09-25) -- a deliberate one-off exception to
the project's default of wandb-off for automated sweep-style runs (see memory
session-workflow-prefs), same exception already made for dispersion's and sampling's
seed reruns. run_phase1/run_phase2/evaluate_switch_point are copied here (not imported
from bo_split_point_navigation.py) with the `experiment.loggers=[]` / `experiment.
create_json=False` overrides dropped, falling back to base_experiment.yaml's `loggers:
[wandb]` default -- bo_split_point_navigation.py itself is left untouched so future BO
campaigns keep the wandb-off default.

Each seed gets its own fresh phase1 (there is only one switch point per seed here, so no
cross-switch-point checkpoint reuse is possible or needed within a seed).

Usage:
    python rerun_seed_navigation.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import bo_split_point_navigation as bo
from het_control.callback import PlainMlpSndCallback

HERE = Path(__file__).resolve().parent
SWITCH_FRAME = 60_000
TOTAL_BUDGET = 8_000_000  # shrunk from bo.TOTAL_BUDGET (12_000_000) per user request, 2026-09-25
import sys
SEEDS = [int(sys.argv[1])]  # one seed per SLURM array task
OUT = HERE / "gradps_results" / f"navigation_seed_rerun_60000_{SEEDS[0]}_snd_20261113.json"
BRANCHES_DIR = HERE / "outputs" / f"branches_seed_rerun_navigation_{SEEDS[0]}_snd_20261113"


def run_phase1(switch_frame: int, seed: int) -> Path:
    """Same as bo.run_phase1 but WITHOUT the loggers=[]/create_json=False overrides."""
    overrides = [
        "experiment.share_policy_params=True",
        "experiment.restore_file=null",
        f"experiment.max_n_frames={switch_frame}",
        f"experiment.checkpoint_interval={switch_frame}",
        f"seed={seed}",
    ]
    exp = bo.build_experiment(overrides)
    exp.run()
    ckpt = exp.folder_name / "checkpoints" / f"checkpoint_{switch_frame}.pt"
    if not ckpt.exists():
        raise RuntimeError(f"phase 1 did not write expected checkpoint at {ckpt}")
    return ckpt


def run_phase2(split_ckpt: Path, total_budget: int, seed: int):
    """Same as bo.run_phase2 but WITHOUT the loggers=[]/create_json=False overrides."""
    overrides = [
        "experiment.share_policy_params=False",
        f"experiment.restore_file={split_ckpt.resolve()}",
        f"experiment.max_n_frames={total_budget}",
        "experiment.checkpoint_interval=0",
        f"seed={seed}",
    ]
    tracker = bo.ReturnTrackerCallback()
    snd_cb = PlainMlpSndCallback()
    exp = bo.build_experiment(overrides, callbacks=[tracker, snd_cb])
    exp.run()
    tail = tracker.history[-bo.TRAIL_ITERS:]
    return float(np.mean(tail)), exp.total_frames, tracker.history, snd_cb.history


def evaluate_switch_point(switch_frame: int, seed: int, run_idx: int, out_dir: Path, total_budget: int):
    t0 = time.time()
    name = f"navigation_seed_rerun_{switch_frame}_run{run_idx}"
    print(f"[rerun] === run {run_idx}: switch_frame={switch_frame} seed={seed} ===", flush=True)

    ckpt = run_phase1(switch_frame, seed)
    print(f"[rerun] phase 1 done ({time.time()-t0:.0f}s elapsed), checkpoint at {ckpt}", flush=True)

    split_ckpt = bo.split_checkpoint_inplace(ckpt, out_dir, name + "_split")
    print(f"[rerun] split checkpoint written to {split_ckpt}", flush=True)

    final_return, final_frames, history, snd_history = run_phase2(split_ckpt, total_budget, seed)
    dt = time.time() - t0
    print(
        f"[rerun] run {run_idx} COMPLETE: switch={switch_frame} seed={seed} "
        f"final_return(avg last {bo.TRAIL_ITERS})={final_return:.4f} "
        f"total_frames={final_frames} wall={dt:.0f}s",
        flush=True,
    )
    return {
        "switch_frame": switch_frame,
        "seed": seed,
        "final_return": final_return,
        "total_frames": final_frames,
        "wall_seconds": dt,
        "return_history": history,
        # (total_frames, SND on loc) at every phase-2 evaluation (every 120k frames).
        "snd_history": snd_history,
    }


def main():
    BRANCHES_DIR.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)

    results = []
    if OUT.exists():
        results = json.loads(OUT.read_text())
        done_seeds = {r["seed"] for r in results}
        print(f"[rerun] resuming, already have seeds {sorted(done_seeds)}", flush=True)
    else:
        done_seeds = set()

    for seed in SEEDS:
        if seed in done_seeds:
            print(f"[rerun] seed={seed} already done, skipping", flush=True)
            continue
        r = evaluate_switch_point(SWITCH_FRAME, seed, run_idx=seed, out_dir=BRANCHES_DIR, total_budget=TOTAL_BUDGET)
        results.append(r)
        OUT.write_text(json.dumps(results, indent=2))
        print(f"[rerun] seed={seed} DONE final_return={r['final_return']:.4f}", flush=True)

    print(f"\n[rerun] ALL DONE. Results written to {OUT}")
    for r in results:
        print(f"  seed={r['seed']} switch_frame={r['switch_frame']} final_return={r['final_return']:.4f}")


if __name__ == "__main__":
    main()
