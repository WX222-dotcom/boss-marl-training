"""Multi-seed, batch (q>1) Bayesian optimization of the dispersion/MADDPG switch point.

Differences from bo_split_point_dispersion.py (single seed, sequential, q=1):
  * Objective at a switch point = MEAN final return over all SEEDS (every candidate is run
    on every seed), so the GP / EI "consult all seeds".
  * Each round evaluates q switch points x len(SEEDS) seeds as parallel sbatch jobs
    (bo_worker_dispersion.py), then refits and proposes the next batch.
  * q>1 uses the kriging-believer heuristic: after picking the top-EI point, add it to the
    data with the GP's posterior mean as a fantasy value, refit, pick the next.
  * Restartable: all state is the per-(switch_frame, seed) result files plus rounds.json.
    Re-running the driver submits only jobs that have neither a result nor a live
    squeue entry. A job that vanished without a result aborts loudly.

Round 0 = initial design (n_initial points, linspace over [low, high]); then
n_bo / q BO rounds.
"""

from __future__ import annotations

import argparse
import getpass
import json
import subprocess
import time
from pathlib import Path

import numpy as np

import bo_split_point_dispersion as bo

HERE = Path(__file__).resolve().parent
SEEDS = [551187437, 847823021, 2005704770]  # high / medium / low (see seed selection)
PY = "/users/6/xingx023/.conda/envs/dico2/bin/python"
POLL_S = 120


def jobname(sf, seed):
    return f"dbo_{sf}_{seed}"


def live_jobs():
    out = subprocess.run(
        ["squeue", "-u", getpass.getuser(), "-h", "-o", "%j"], capture_output=True, text=True, check=True
    ).stdout.split()
    return set(out)


def submit(sf, seed, root: Path, args):
    cmd = [
        "sbatch", "--parsable", f"--job-name={jobname(sf, seed)}",
        f"--partition={args.partition}", "--gres=gpu:1", "--cpus-per-task=4",
        "--mem=32G", "--time=24:00:00",
        f"--output={root}/logs/{jobname(sf, seed)}_%j.log",
        "--wrap",
        f"cd {HERE} && {PY} bo_worker_dispersion.py --switch-frame {sf} --seed {seed} "
        f"--out {root}/results/sf{sf}_seed{seed}.json --cache-dir {root}/p1_cache "
        f"--work-dir {root}/work" + (" --smoke-test" if args.smoke_test else ""),
    ]
    jid = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    print(f"[driver] submitted {jobname(sf, seed)} -> job {jid}", flush=True)


def result_path(root, sf, seed):
    return root / "results" / f"sf{sf}_seed{seed}.json"


def run_round(frames, root: Path, args):
    """Block until every (frame, seed) of this round has a result file."""
    todo = [(f, s) for f in frames for s in SEEDS if not result_path(root, f, s).exists()]
    live = live_jobs()
    for f, s in todo:
        if jobname(f, s) not in live:
            submit(f, s, root, args)
    while True:
        missing = [(f, s) for f, s in todo if not result_path(root, f, s).exists()]
        if not missing:
            return
        live = live_jobs()
        dead = [(f, s) for f, s in missing if jobname(f, s) not in live]
        if dead:
            # one more look: the result file may have landed between the two checks
            time.sleep(10)
            dead = [(f, s) for f, s in dead if not result_path(root, f, s).exists()]
            if dead:
                raise RuntimeError(
                    f"jobs left the queue without a result: {dead}. Check {root}/logs/, "
                    "fix, and re-run the driver (it resubmits only missing evaluations)."
                )
        print(f"[driver] {time.strftime('%H:%M:%S')} waiting on {len(missing)}/{len(todo)} jobs",
              flush=True)
        time.sleep(POLL_S)


def pooled(root: Path, frames):
    """switch_frame -> (mean over seeds, per-seed returns). Only frames with all seeds."""
    out = {}
    for f in frames:
        rs = [json.loads(result_path(root, f, s).read_text())["final_return"] for s in SEEDS]
        out[f] = (float(np.mean(rs)), rs)
    return out


def propose_batch(frames, ys, low, high, q):
    """Top-EI point, then kriging-believer fantasy for the rest."""
    frames, ys, batch = list(frames), list(ys), []
    for _ in range(q):
        nxt, _, cand, mu, _, _ = bo.propose_next(
            frames, ys, low, high, min_gap=1.5 * bo.FRAMES_PER_ITER
        )
        # GP posterior mean at nxt is the fantasy value
        fantasy = float(mu[int(np.where(cand == nxt)[0][0])])
        batch.append(nxt)
        frames.append(nxt)
        ys.append(fantasy)
    return batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="campaign dir (state lives here)")
    ap.add_argument("--low", type=int, default=600_000)
    ap.add_argument("--high", type=int, default=8_400_000)
    ap.add_argument("--n-initial", type=int, default=3)
    ap.add_argument("--n-bo", type=int, default=6, help="total BO points; rounds = n_bo / q")
    ap.add_argument("--q", type=int, default=2)
    ap.add_argument("--partition", default="a100-4,a100-8,v100")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()
    assert args.n_bo % args.q == 0, "n_bo must be a multiple of q"

    root = args.root.resolve()
    for d in ("results", "logs", "p1_cache", "work"):
        (root / d).mkdir(parents=True, exist_ok=True)
    rounds_file = root / "rounds.json"
    rounds = json.loads(rounds_file.read_text()) if rounds_file.exists() else []

    low, high = (args.low, args.high)
    if args.smoke_test:
        low, high = 12_000, 48_000

    # ---- round 0: initial design ----
    if not rounds:
        init = [bo.round_to_grid(low + f * (high - low), low, high)
                for f in np.linspace(0.0, 1.0, args.n_initial)]
        rounds.append(init)
        rounds_file.write_text(json.dumps(rounds))
    n_rounds = 1 + args.n_bo // args.q

    r = 0
    while True:
        print(f"[driver] === round {r}: switch frames {rounds[r]} x seeds {SEEDS} ===", flush=True)
        run_round(rounds[r], root, args)
        done = [f for rd in rounds[: r + 1] for f in rd]
        pool = pooled(root, done)
        for f in done:
            m, rs = pool[f]
            print(f"[driver]   switch={f}: mean={m:.4f} seeds={[round(x, 4) for x in rs]}", flush=True)
        best = max(done, key=lambda f: pool[f][0])
        print(f"[driver] best so far: switch={best} mean={pool[best][0]:.4f}", flush=True)
        if r + 1 >= n_rounds:
            break
        if r + 1 >= len(rounds):  # propose only if not already decided (restart safety)
            batch = propose_batch(done, [pool[f][0] for f in done], low, high, args.q)
            print(f"[driver] EI/kriging-believer proposes {batch}", flush=True)
            rounds.append(batch)
            rounds_file.write_text(json.dumps(rounds))
        r += 1

    summary = {
        str(f): {"mean": pool[f][0], "per_seed": dict(zip(map(str, SEEDS), pool[f][1]))}
        for f in done
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[driver] DONE. best switch={best} mean={pool[best][0]:.4f}; wrote {root}/summary.json")


if __name__ == "__main__":
    main()
