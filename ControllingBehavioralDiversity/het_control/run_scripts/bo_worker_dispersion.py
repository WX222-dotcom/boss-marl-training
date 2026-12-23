"""One (switch_frame, seed) evaluation for the multi-seed dispersion BO campaign.

Called by bo_multiseed_driver_dispersion.py via sbatch, one job per (switch_frame, seed).
Reuses bo_split_point_dispersion.evaluate_switch_point unchanged (phase 1 shared -> split
-> phase 2 unshared, fixed TOTAL_BUDGET, last-5-iter mean objective).

Phase-1 reuse across jobs: a persistent per-seed cache dir holds every finished phase-1
checkpoint (<cache-dir>/seed<S>/checkpoint_<frame>.pt). A job resumes from the largest
cached frame < its switch_frame. The resume happens on a PRIVATE COPY in the job's work
dir, because on restore BenchMARL writes the new checkpoint next to the restored file
(folder_name = restore_file.parent.parent) -- two concurrent jobs of the same seed must
not share that folder. Cache entries are written with tmp+rename so a reader never sees a
half-written file. Cache is per seed: phase 1 is seed-dependent.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import bo_split_point_dispersion as bo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--switch-frame", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True, help="result json for this evaluation")
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    total_budget = 72_000 if args.smoke_test else bo.TOTAL_BUDGET
    sf, seed = args.switch_frame, args.seed
    seed_cache = args.cache_dir / f"seed{seed}"
    seed_cache.mkdir(parents=True, exist_ok=True)
    work = args.work_dir / f"s{seed}_f{sf}"
    if work.exists():  # leftover from a failed earlier attempt
        shutil.rmtree(work)
    (work / "p1" / "checkpoints").mkdir(parents=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    cached = {
        int(f.stem.split("_")[1]): f for f in seed_cache.glob("checkpoint_*.pt")
    }
    cache = {}
    if sf in cached:
        cache[sf] = cached[sf]  # exact hit: read-only use, no copy needed
    else:
        base = max((f for f in cached if f < sf), default=None)
        if base is not None:
            priv = work / "p1" / "checkpoints" / f"checkpoint_{base}.pt"
            shutil.copy(cached[base], priv)
            cache[base] = priv
    print(f"[worker] seed={seed} switch={sf} cache_frames={sorted(cached)} "
          f"using={sorted(cache)}", flush=True)

    t0 = time.time()
    run_idx = int(os.environ.get("SLURM_JOB_ID", 0))
    result = bo.evaluate_switch_point(sf, seed, run_idx, work / "branches", total_budget, cache)
    result["seed"] = seed

    # publish this phase-1 checkpoint to the shared cache for later rounds
    if sf not in cached:
        tmp = seed_cache / f".tmp_checkpoint_{sf}_{run_idx}.pt"
        shutil.copy(cache[sf], tmp)
        tmp.rename(seed_cache / f"checkpoint_{sf}.pt")

    result["worker_wall_seconds"] = time.time() - t0
    tmp_out = args.out.with_suffix(".tmp")
    tmp_out.write_text(json.dumps(result, indent=2))
    tmp_out.rename(args.out)
    shutil.rmtree(work, ignore_errors=True)  # split checkpoints are ~500MB each
    print(f"[worker] DONE seed={seed} switch={sf} return={result['final_return']:.4f}", flush=True)


if __name__ == "__main__":
    main()
