"""Bayesian optimization over the shared/split switch point for dispersion/MADDPG.

Direct port of bo_split_point_navigation.py (see that file's docstring and
experiment-note.txt section 14b for the full method writeup) to dispersion/MADDPG (4
agents, off-policy, 6_000 frames/iteration) instead of navigation/IPPO (2 agents,
on-policy, 60_000 frames/iteration). Same protocol: every candidate switch point trains
to the SAME fixed total frame budget, phase 1 (shared) -> split -> phase 2 (unshared) run
IN-PROCESS back to back on this session's own GPU, reusing split_checkpoint.py's
_expand/_assert_shared as a library import.

TOTAL_BUDGET is 12_240_000 (2026-09-15: bumped 20% from the original 10_200_000 dispersion
convention from experiment-note.txt sections 3/9-12 -- still an exact multiple of
FRAMES_PER_ITER, now 2040 iterations). Because dispersion collects only 6_000
frames/iteration against navigation's 60_000, a fixed-total-budget evaluation here is
~2040 iterations vs navigation's ~200 -- roughly 10x the iterations, hence roughly 10x
the wall time per evaluation at a similar per-iteration cost. Budget campaign size
(--n-initial/--n-bo) accordingly; a full 8-run campaign like navigation's is NOT a ~2
hour job here. Section 3 measured dispersion/MADDPG
solo throughput at 8.8 s/iter on an A40 (0.114 it/s) -- run --smoke-test first to get a
real per-iteration number on whatever GPU this session actually has before committing to
a campaign size.

Unlike navigation (where earlier switch points were better), the section 12 sweep found
the OPPOSITE trend for dispersion within [1.2M, 4.8M]: later switch points scored higher
(switch@800/4.8M: 0.996 vs switch@200/1.2M: 0.960). That sweep never explored switch
points past 4.8M (the shared phase it reused only ran that far), so whether the optimum
sits even later, or is an interior peak, is exactly what this search is for.

Usage:
    python bo_split_point_dispersion.py --smoke-test      # tiny sanity run
    python bo_split_point_dispersion.py                   # full campaign
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import split_checkpoint as sc  # noqa: E402  (reuse _expand / _assert_shared)

from benchmarl.experiment.callback import Callback  # noqa: E402
from benchmarl.experiment.experiment import Experiment  # noqa: E402
from benchmarl.hydra_config import (  # noqa: E402
    load_algorithm_config_from_hydra,
    load_experiment_config_from_hydra,
    load_model_config_from_hydra,
    load_task_config_from_hydra,
)

CONF_DIR = str(Path(__file__).resolve().parent.parent / "conf")
HERE = Path(__file__).resolve().parent
N_AGENTS = 4
FRAMES_PER_ITER = 6_000
TOTAL_BUDGET = 12_240_000  # 2026-09-15: bumped 20% from the original dispersion/MADDPG
                            # convention (10_200_000, experiment-note.txt SS3/9-12).
                            # 2040 iterations, still an exact multiple of FRAMES_PER_ITER.
TRAIL_ITERS = 5  # average the last N iterations of phase 2 as the noise-damped objective


class ReturnTrackerCallback(Callback):
    def __init__(self):
        super().__init__()
        self.history = []

    def on_batch_collected(self, batch):
        self.history.append(float(self.experiment.mean_return))


def build_experiment(overrides, callbacks=None) -> Experiment:
    with initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg = compose(config_name="dispersion_maddpg_split_config", overrides=overrides)
    algorithm_config = load_algorithm_config_from_hydra(cfg.algorithm)
    experiment_config = load_experiment_config_from_hydra(cfg.experiment)
    task_config = load_task_config_from_hydra(cfg.task, "vmas/dispersion")
    model_config = load_model_config_from_hydra(cfg.model)
    critic_model_config = load_model_config_from_hydra(cfg.critic_model)
    return Experiment(
        task=task_config,
        algorithm_config=algorithm_config,
        model_config=model_config,
        critic_model_config=critic_model_config,
        seed=cfg.seed,
        config=experiment_config,
        callbacks=callbacks or [],
    )


def run_phase1(switch_frame: int, seed: int, cache: Dict[int, Path]) -> Path:
    """Train phase 1 (shared params) up to switch_frame, reusing the nearest smaller
    cached checkpoint from an earlier evaluation in this campaign instead of training
    from scratch every time. Every candidate switch_frame in a campaign shares the same
    seed and phase-1 config, so a shorter switch point's phase 1 is deterministically a
    prefix of a longer one's -- retraining that shared prefix from zero is pure waste.
    Safe to resume mid-phase-1 because experiment.py's optimizer-state checkpointing
    (see CLAUDE.md's Framework facts) makes a restore behave like uninterrupted training
    instead of resetting Adam's moments.
    """
    if switch_frame in cache:
        print(f"[bo] phase 1 cache hit: reusing checkpoint at {switch_frame} frames", flush=True)
        return cache[switch_frame]

    base_frame = max((f for f in cache if f < switch_frame), default=None)
    if base_frame is None:
        overrides = [
            "experiment.share_policy_params=True",
            "experiment.restore_file=null",
            f"experiment.max_n_frames={switch_frame}",
            f"experiment.checkpoint_interval={switch_frame}",
            "experiment.loggers=[]",
            "experiment.create_json=False",
            f"seed={seed}",
        ]
    else:
        print(
            f"[bo] phase 1 cache partial hit: resuming from {base_frame} frames, "
            f"training {switch_frame - base_frame} new frames instead of {switch_frame}",
            flush=True,
        )
        overrides = [
            "experiment.share_policy_params=True",
            f"experiment.restore_file={cache[base_frame].resolve()}",
            f"experiment.max_n_frames={switch_frame}",
            # NOT (switch_frame - base_frame): the save trigger in experiment.py:617-618
            # is total_frames % checkpoint_interval == 0, an ABSOLUTE check -- so the
            # interval must divide switch_frame itself, same as the from-scratch case.
            f"experiment.checkpoint_interval={switch_frame}",
            "experiment.loggers=[]",
            "experiment.create_json=False",
            f"seed={seed}",
        ]

    exp = build_experiment(overrides)
    exp.run()
    ckpt = exp.folder_name / "checkpoints" / f"checkpoint_{switch_frame}.pt"
    if not ckpt.exists():
        raise RuntimeError(f"phase 1 did not write expected checkpoint at {ckpt}")
    cache[switch_frame] = ckpt
    return ckpt


def split_checkpoint_inplace(ckpt_path: Path, out_dir: Path, name: str) -> Path:
    checkpoint = torch.load(ckpt_path)  # no map_location: keep tensors on their cuda device
    loss_keys = [k for k in checkpoint if k.startswith("loss_")]
    assert len(loss_keys) == 1, loss_keys
    target_loss_key = loss_keys[0]

    sc._assert_shared(checkpoint[target_loss_key], "actor", target_loss_key)
    checkpoint[target_loss_key], n1 = sc._expand(
        checkpoint[target_loss_key], N_AGENTS, "actor", target_loss_key
    )

    policy_sd = checkpoint["collector"]["policy_state_dict"]
    sc._assert_shared(policy_sd, None, "collector.policy_state_dict")
    checkpoint["collector"]["policy_state_dict"], n2 = sc._expand(
        policy_sd, N_AGENTS, None, "collector.policy_state_dict"
    )

    n3 = 0
    optimizers = checkpoint.get("optimizers")
    if optimizers is not None:
        for opt_key in list(optimizers):
            label = f"optimizers[{opt_key}]"
            sc._assert_shared(optimizers[opt_key], "actor", label)
            optimizers[opt_key], n = sc._expand(optimizers[opt_key], N_AGENTS, "actor", label)
            n3 += n

    if n1 + n2 + n3 == 0:
        raise RuntimeError("split_checkpoint_inplace expanded nothing -- check key names")

    branch_folder = out_dir / name
    checkpoint_folder = branch_folder / "checkpoints"
    checkpoint_folder.mkdir(parents=True, exist_ok=False)
    out_file = checkpoint_folder / ckpt_path.name
    torch.save(checkpoint, out_file)
    return out_file


def run_phase2(split_ckpt: Path, total_budget: int, seed: int):
    overrides = [
        "experiment.share_policy_params=False",
        f"experiment.restore_file={split_ckpt.resolve()}",
        f"experiment.max_n_frames={total_budget}",
        "experiment.checkpoint_interval=0",
        "experiment.loggers=[]",
        "experiment.create_json=False",
        f"seed={seed}",
    ]
    tracker = ReturnTrackerCallback()
    exp = build_experiment(overrides, callbacks=[tracker])
    exp.run()
    tail = tracker.history[-TRAIL_ITERS:]
    return float(np.mean(tail)), exp.total_frames, tracker.history


def evaluate_switch_point(
    switch_frame: int,
    seed: int,
    run_idx: int,
    out_dir: Path,
    total_budget: int,
    phase1_cache: Dict[int, Path],
):
    t0 = time.time()
    name = f"dispersion_bo_{switch_frame}_run{run_idx}"
    print(f"[bo] === run {run_idx}: switch_frame={switch_frame} ===", flush=True)

    ckpt = run_phase1(switch_frame, seed, phase1_cache)
    print(f"[bo] phase 1 done ({time.time()-t0:.0f}s elapsed), checkpoint at {ckpt}", flush=True)

    split_ckpt = split_checkpoint_inplace(ckpt, out_dir, name + "_split")
    print(f"[bo] split checkpoint written to {split_ckpt}", flush=True)

    final_return, final_frames, history = run_phase2(split_ckpt, total_budget, seed)
    dt = time.time() - t0
    print(
        f"[bo] run {run_idx} COMPLETE: switch={switch_frame} "
        f"final_return(avg last {TRAIL_ITERS})={final_return:.4f} "
        f"total_frames={final_frames} wall={dt:.0f}s",
        flush=True,
    )
    return {
        "switch_frame": switch_frame,
        "final_return": final_return,
        "total_frames": final_frames,
        "wall_seconds": dt,
        "return_history": history,
    }


# --------------------------------------------------------------------------------------
# BO machinery: 1D GP + Expected Improvement over a grid of valid switch frames
# --------------------------------------------------------------------------------------


def make_gp():
    kernel = Matern(length_scale=0.2, length_scale_bounds=(0.05, 1.0), nu=2.5) + WhiteKernel(
        noise_level=1e-2, noise_level_bounds=(1e-4, 1.0)
    )
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=5)


def expected_improvement(mu, sigma, best_y, xi=0.01):
    sigma = np.maximum(sigma, 1e-9)
    imp = mu - best_y - xi
    z = imp / sigma
    ei = imp * norm.cdf(z) + sigma * norm.pdf(z)
    ei[sigma < 1e-9] = 0.0
    return ei


def propose_next(observed_frames, observed_returns, low, high, min_gap):
    candidates = np.arange(low, high + 1, FRAMES_PER_ITER)
    x_candidates = (candidates - low) / (high - low)
    x_obs = (np.array(observed_frames) - low) / (high - low)
    y_obs = np.array(observed_returns)

    gp = make_gp()
    gp.fit(x_obs.reshape(-1, 1), y_obs)
    mu, sigma = gp.predict(x_candidates.reshape(-1, 1), return_std=True)
    ei = expected_improvement(mu, sigma, y_obs.max())

    # forbid candidates too close to an existing observation
    for f in observed_frames:
        ei[np.abs(candidates - f) < min_gap] = -np.inf

    best_idx = int(np.argmax(ei))
    return int(candidates[best_idx]), gp, candidates, mu, sigma, ei


def round_to_grid(x, low, high):
    f = low + round((x - low) / FRAMES_PER_ITER) * FRAMES_PER_ITER
    return int(min(max(f, low), high))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true", help="tiny sanity run")
    parser.add_argument("--low", type=int, default=600_000)
    parser.add_argument("--high", type=int, default=8_400_000)
    parser.add_argument("--n-initial", type=int, default=3)
    parser.add_argument("--n-bo", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out", type=Path, default=HERE / "gradps_results" / "dispersion_bo_results.json"
    )
    parser.add_argument(
        "--branches-dir", type=Path, default=HERE / "outputs" / "branches_bo_dispersion"
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Existing results JSON (same fixed-total-budget protocol) to warm-start "
        "from -- skips the initial design and reuses those evaluations, then runs "
        "--n-bo more EI-guided evaluations under the (possibly widened) --low/--high.",
    )
    args = parser.parse_args()

    args.branches_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    if args.smoke_test:
        low, high, total_budget = 12_000, 48_000, 72_000
        n_initial, n_bo = 2, 1
    else:
        low, high, total_budget = args.low, args.high, TOTAL_BUDGET
        n_initial, n_bo = args.n_initial, args.n_bo

    phase1_cache: Dict[int, Path] = {}

    run_idx = 0
    if args.resume_from is not None:
        results = json.loads(args.resume_from.read_text())
        run_idx = len(results)
        print(f"[bo] resumed {run_idx} evaluations from {args.resume_from}", flush=True)
    else:
        results = []
        # ---- initial design: evenly spaced across [low, high] ----
        init_fracs = np.linspace(0.0, 1.0, n_initial)
        init_frames = [round_to_grid(low + f * (high - low), low, high) for f in init_fracs]
        for switch_frame in init_frames:
            r = evaluate_switch_point(
                switch_frame, args.seed, run_idx, args.branches_dir, total_budget, phase1_cache
            )
            results.append(r)
            run_idx += 1
            args.out.write_text(json.dumps(results, indent=2))

    # ---- BO-guided evaluations ----
    for _ in range(n_bo):
        observed_frames = [r["switch_frame"] for r in results]
        observed_returns = [r["final_return"] for r in results]
        next_frame, *_ = propose_next(
            observed_frames, observed_returns, low, high, min_gap=1.5 * FRAMES_PER_ITER
        )
        print(f"[bo] EI proposes switch_frame={next_frame}", flush=True)
        r = evaluate_switch_point(
            next_frame, args.seed, run_idx, args.branches_dir, total_budget, phase1_cache
        )
        results.append(r)
        run_idx += 1
        args.out.write_text(json.dumps(results, indent=2))

    best = max(results, key=lambda r: r["final_return"])
    print(f"\n[bo] DONE. Best switch_frame={best['switch_frame']} return={best['final_return']:.4f}")
    print(f"[bo] wrote {len(results)} evaluations to {args.out}")


if __name__ == "__main__":
    main()
