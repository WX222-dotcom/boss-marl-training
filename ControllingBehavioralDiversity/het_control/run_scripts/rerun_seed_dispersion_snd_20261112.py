"""[2026-11-12 SND variant of rerun_seed_dispersion_20261110.py: identical protocol, plus
PlainMlpSndCallback logging SND at each phase-2 evaluation into the result JSON
(`snd_history`) and wandb `eval/<group>/snd`. No checkpoints needed.]

Noise-control reruns of the dispersion/MADDPG switch-point BO campaign's winning
switch point (see gradps_results/dispersion_bo_results_20260915.json: switch_frame=
2,586,000 -> final_return=0.0430, best of 8, seed 0 only). Runs the SAME evaluation
protocol as bo_split_point_dispersion.py's evaluate_switch_point (phase 1 shared ->
split -> phase 2 unshared, fixed TOTAL_BUDGET, last-5-iter mean objective) at two
randomly-drawn seeds (SEEDS below, distinct from the existing seed=0 run), sequentially,
to check whether 2,586,000 holds up as a confident single answer rather than a seed-0
artifact -- same motivation as tag's/sampling's still-pending seed-rerun step (see
experiment-note.txt sections 17/18, memory tag-split-experiments /
sampling-split-experiments).

WANDB ON for this rerun (user request, 2026-09-24) -- a deliberate one-off exception to
the project's default of wandb-off for automated sweep-style runs (see memory
session-workflow-prefs), same exception already made for the sampling BO campaign.
run_phase1/run_phase2/evaluate_switch_point are copied here (not imported from
bo_split_point_dispersion.py) with the `experiment.loggers=[]` / `experiment.
create_json=False` overrides dropped, falling back to base_experiment.yaml's `loggers:
[wandb]` default -- bo_split_point_dispersion.py itself is left untouched so future BO
campaigns keep the wandb-off default.

Each seed gets its own fresh phase1_cache (there is only one switch point per seed here,
so no cross-switch-point reuse is possible or needed within a seed; reuse ACROSS seeds
would be wrong since phase 1 training is seed-dependent).

Usage:
    python rerun_seed_dispersion.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict

import numpy as np

import bo_split_point_dispersion as bo
from het_control.callback import PlainMlpSndCallback

HERE = Path(__file__).resolve().parent
SWITCH_FRAME = 2_586_000
import sys
SEEDS = [int(sys.argv[1])]  # one seed per SLURM array task; existing: 0, 1358244718, 2079420767, 1739565901
OUT = HERE / "gradps_results" / f"dispersion_seed_rerun_2586000_{SEEDS[0]}_snd_20261112.json"
BRANCHES_DIR = HERE / "outputs" / f"branches_seed_rerun_dispersion_{SEEDS[0]}_snd_20261112"


def run_phase1(switch_frame: int, seed: int, cache: Dict[int, Path]) -> Path:
    """Same as bo.run_phase1 but WITHOUT the loggers=[]/create_json=False overrides."""
    if switch_frame in cache:
        print(f"[rerun] phase 1 cache hit: reusing checkpoint at {switch_frame} frames", flush=True)
        return cache[switch_frame]

    base_frame = max((f for f in cache if f < switch_frame), default=None)
    if base_frame is None:
        overrides = [
            "experiment.share_policy_params=True",
            "experiment.restore_file=null",
            f"experiment.max_n_frames={switch_frame}",
            f"experiment.checkpoint_interval={switch_frame}",
            f"seed={seed}",
        ]
    else:
        print(
            f"[rerun] phase 1 cache partial hit: resuming from {base_frame} frames",
            flush=True,
        )
        overrides = [
            "experiment.share_policy_params=True",
            f"experiment.restore_file={cache[base_frame].resolve()}",
            f"experiment.max_n_frames={switch_frame}",
            f"experiment.checkpoint_interval={switch_frame}",
            f"seed={seed}",
        ]

    exp = bo.build_experiment(overrides)
    exp.run()
    ckpt = exp.folder_name / "checkpoints" / f"checkpoint_{switch_frame}.pt"
    if not ckpt.exists():
        raise RuntimeError(f"phase 1 did not write expected checkpoint at {ckpt}")
    cache[switch_frame] = ckpt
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
    name = f"dispersion_seed_rerun_{switch_frame}_run{run_idx}"
    print(f"[rerun] === run {run_idx}: switch_frame={switch_frame} seed={seed} ===", flush=True)

    ckpt = run_phase1(switch_frame, seed, {})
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
        # (total_frames, SND) at every evaluation in phase 2 (every 120k frames). Phase 1 is
        # shared, so SND is 0 there by construction.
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
        r = evaluate_switch_point(SWITCH_FRAME, seed, run_idx=seed, out_dir=BRANCHES_DIR, total_budget=bo.TOTAL_BUDGET)
        results.append(r)
        OUT.write_text(json.dumps(results, indent=2))
        print(f"[rerun] seed={seed} DONE final_return={r['final_return']:.4f}", flush=True)

    print(f"\n[rerun] ALL DONE. Results written to {OUT}")
    for r in results:
        print(f"  seed={r['seed']} switch_frame={r['switch_frame']} final_return={r['final_return']:.4f}")


if __name__ == "__main__":
    main()
