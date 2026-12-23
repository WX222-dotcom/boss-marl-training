"""Bayesian optimization over the shared/split switch point for navigation/IPPO.

Objective: final mean return, averaged over the last few iterations of phase 2, with
EVERY candidate switch point trained to the SAME fixed total frame budget (matches the
protocol already used for dispersion/MADDPG in experiment-note.txt SS9-12). We are
maximizing return, so the GP/EI machinery below works on -return internally in the usual
"minimize" convention and reports return in the un-negated sign everywhere else.

Runs phase 1 (share_policy_params=True, stop at the candidate switch point) and phase 2
(share_policy_params=False, restore from the split checkpoint, run to the total budget)
IN-PROCESS, back to back, reusing this session's own GPU (no sbatch needed -- this shell
is already inside a SLURM allocation with an L40S). The parameter-sharing rewrite reuses
split_checkpoint.py's _expand/_assert_shared directly as a library import instead of
shelling out to the CLI script, so everything for one evaluation happens in one Python
process.

Usage:
    python bo_split_point_navigation.py --smoke-test      # tiny sanity run, ~2 min
    python bo_split_point_navigation.py                   # full campaign
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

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
N_AGENTS = 2
FRAMES_PER_ITER = 60_000
TOTAL_BUDGET = 12_000_000  # 2026-09-15: bumped 20% from navigation's established
                            # convention (10_000_000). Unlike the old value, this is an
                            # exact multiple of FRAMES_PER_ITER -- 200 iterations, no
                            # overshoot (the old 10_000_000 overshot to 10_020_000/167).
TRAIL_ITERS = 5  # average the last N iterations of phase 2 as the noise-damped objective


class ReturnTrackerCallback(Callback):
    def __init__(self):
        super().__init__()
        self.history = []

    def on_batch_collected(self, batch):
        self.history.append(float(self.experiment.mean_return))


def build_experiment(overrides, callbacks=None) -> Experiment:
    with initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg = compose(config_name="navigation_ippo_split_config", overrides=overrides)
    algorithm_config = load_algorithm_config_from_hydra(cfg.algorithm)
    experiment_config = load_experiment_config_from_hydra(cfg.experiment)
    task_config = load_task_config_from_hydra(cfg.task, "vmas/navigation")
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


def run_phase1(switch_frame: int, seed: int) -> Path:
    overrides = [
        "experiment.share_policy_params=True",
        "experiment.restore_file=null",
        f"experiment.max_n_frames={switch_frame}",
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


def evaluate_switch_point(switch_frame: int, seed: int, run_idx: int, out_dir: Path, total_budget: int):
    t0 = time.time()
    name = f"navigation_bo_{switch_frame}_run{run_idx}"
    print(f"[bo] === run {run_idx}: switch_frame={switch_frame} ===", flush=True)

    ckpt = run_phase1(switch_frame, seed)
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
    parser.add_argument("--smoke-test", action="store_true", help="tiny sanity run, ~2 min")
    parser.add_argument("--low", type=int, default=600_000)
    parser.add_argument("--high", type=int, default=8_400_000)
    parser.add_argument("--n-initial", type=int, default=3)
    parser.add_argument("--n-bo", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out", type=Path, default=HERE / "gradps_results" / "navigation_bo_results.json"
    )
    parser.add_argument(
        "--branches-dir", type=Path, default=HERE / "outputs" / "branches_bo_navigation"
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
        low, high, total_budget = 120_000, 480_000, 720_000
        n_initial, n_bo = 2, 1
    else:
        low, high, total_budget = args.low, args.high, TOTAL_BUDGET
        n_initial, n_bo = args.n_initial, args.n_bo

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
            r = evaluate_switch_point(switch_frame, args.seed, run_idx, args.branches_dir, total_budget)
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
        r = evaluate_switch_point(next_frame, args.seed, run_idx, args.branches_dir, total_budget)
        results.append(r)
        run_idx += 1
        args.out.write_text(json.dumps(results, indent=2))

    best = max(results, key=lambda r: r["final_return"])
    print(f"\n[bo] DONE. Best switch_frame={best['switch_frame']} return={best['final_return']:.4f}")
    print(f"[bo] wrote {len(results)} evaluations to {args.out}")


if __name__ == "__main__":
    main()
