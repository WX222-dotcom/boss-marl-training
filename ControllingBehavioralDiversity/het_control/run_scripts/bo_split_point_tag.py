"""Bayesian optimization over the shared/split switch point for simple_tag/IPPO.

Port of bo_split_point_navigation.py (method writeup: experiment-note.txt section 14b) and
bo_split_point_dispersion.py (phase-1 cache) to vmas/simple_tag, which differs in three
ways that matter. Agreed plan: experiment-note.txt section 17 ("PLANNED").

1. TWO AGENT GROUPS. simple_tag has "adversary" (2 predators) and "agents" (1 prey). Only
   the adversary group is split; the 1-member prey group is left untouched (sharing is a
   no-op for it). The checkpoint rewrite therefore mirrors split_checkpoint.py's
   multi-group path (--group adversary): loss_adversary, that group's module.<i>. slot in
   collector.policy_state_dict, and only the "adversary/"-prefixed optimizer entries.
   bo_split_point_navigation.py's single-loss_-key assertion would crash here.

2. OBJECTIVE IS ADVERSARY-ONLY. Experiment.mean_return is the UNWEIGHTED MEAN OF BOTH
   GROUPS' per-step reward_mean (logger.py log_collection), and predator/prey rewards
   roughly cancel in tag, so it says almost nothing about whether splitting helped the
   predators. The objective here is the adversary group's per-step reward_mean, read from
   the collected batch in a callback (logger.py and mean_return are deliberately left
   untouched, so the navigation/dispersion campaigns keep their metric). The default
   mean_return is still recorded alongside, for reference only.

3. FULL SELF-PLAY, NO PREY FREEZE. Matches conf/simple_tag_ippo_split_config.yaml and the
   three 2026-09-10 branches (section 17). The adversary's target is non-stationary in
   every run, so returns are noisy -- see section 17: the existing arms differ by less
   than their eval noise. A single-seed search therefore only NOMINATES switch points;
   re-run the top candidates on more seeds with --eval-points (see below).

Protocol: every candidate switch point trains to the SAME fixed total budget
(TOTAL_BUDGET = 12_000_000 frames = 200 iterations x 60_000, on-policy). Phase 1
(share_policy_params=True, stop at the switch point) and phase 2 (share_policy_params=
False, restore from the split checkpoint) run in-process back to back. Phase 1 is cached
within a campaign (same seed => a shorter switch point's phase 1 is a prefix of a longer
one's), exactly as in the dispersion script.

Usage (ALWAYS pass an explicit --out and --branches-dir, --smoke-test included: smoke
runs otherwise write to the same default paths as a real campaign and clobber it):
    python bo_split_point_tag.py --smoke-test --cpu \\
        --out gradps_results/tag_bo_smoke.json --branches-dir outputs/branches_bo_tag_smoke
    python bo_split_point_tag.py --low 60_000 --high 10_800_000 --n-initial 3 --n-bo 5 \\
        --out gradps_results/tag_bo_results_<date>.json \\
        --branches-dir outputs/branches_bo_tag_<date>
    # seed re-runs of chosen switch points (no BO, ascending order shares phase-1 cache):
    python bo_split_point_tag.py --seed 1 --eval-points 1_200_000 4_800_000 \\
        --out gradps_results/tag_bo_seed1.json --branches-dir outputs/branches_bo_tag_seed1
    # common prey (same checkpoint for every method; frozen from frame 0, both phases):
    python bo_split_point_tag.py ... --prey-ckpt <stock-Mlp run>/checkpoints/checkpoint_<N>.pt
"""

from __future__ import annotations

import argparse
import json
import os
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
from het_control.callback import FixedPrey, PreyFreeze  # noqa: E402
from benchmarl.experiment.experiment import Experiment  # noqa: E402
from benchmarl.hydra_config import (  # noqa: E402
    load_algorithm_config_from_hydra,
    load_experiment_config_from_hydra,
    load_model_config_from_hydra,
    load_task_config_from_hydra,
)

CONF_DIR = str(Path(__file__).resolve().parent.parent / "conf")
HERE = Path(__file__).resolve().parent
SPLIT_GROUP = "adversary"  # the group whose policy is split; the prey group is untouched
N_AGENTS = 2  # members of SPLIT_GROUP (task/vmas/simple_tag.yaml num_adversaries)
REAL_FRAMES_PER_ITER = 60_000
# Prey freeze (set from --prey-freeze-after in main(); None = full self-play, the original
# campaigns' protocol). Applied in BOTH phases via build_experiment.
PREY_FREEZE_AFTER = None
# Common prey (from --prey-ckpt): checkpoint whose 'agents' actor is loaded and frozen from
# frame 0 in BOTH phases (FixedPrey). Mutually exclusive with PREY_FREEZE_AFTER.
PREY_CKPT = None
FRAMES_PER_ITER = REAL_FRAMES_PER_ITER  # rebound in main() ONLY for --smoke-test
TOTAL_BUDGET = 12_000_000  # 200 iterations, exact multiple of FRAMES_PER_ITER
TRAIL_ITERS = 5  # average the last N iterations of phase 2 as the noise-damped objective


class ReturnTrackerCallback(Callback):
    """Records, once per iteration, the adversary group's per-step reward_mean (the BO
    objective) and Experiment.mean_return (unweighted mean over both groups; reference)."""

    def __init__(self):
        super().__init__()
        self.adversary_history = []
        self.mean_return_history = []

    def on_batch_collected(self, batch):
        logger = self.experiment.logger
        # same accessor log_collection uses for collection/<group>/reward/reward_mean
        reward = logger._get_reward(SPLIT_GROUP, batch)
        self.adversary_history.append(float(reward.mean()))
        self.mean_return_history.append(float(self.experiment.mean_return))


def build_experiment(overrides, callbacks=None) -> Experiment:
    with initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg = compose(config_name="simple_tag_ippo_split_config", overrides=overrides)
    algorithm_config = load_algorithm_config_from_hydra(cfg.algorithm)
    experiment_config = load_experiment_config_from_hydra(cfg.experiment)
    task_config = load_task_config_from_hydra(cfg.task, "vmas/simple_tag")
    model_config = load_model_config_from_hydra(cfg.model)
    critic_model_config = load_model_config_from_hydra(cfg.critic_model)
    return Experiment(
        task=task_config,
        algorithm_config=algorithm_config,
        model_config=model_config,
        critic_model_config=critic_model_config,
        seed=cfg.seed,
        config=experiment_config,
        callbacks=(callbacks or [])
        + ([PreyFreeze(PREY_FREEZE_AFTER)] if PREY_FREEZE_AFTER is not None else [])
        + ([FixedPrey(PREY_CKPT)] if PREY_CKPT is not None else []),
    )


def device_overrides(cpu: bool):
    """Per-call overrides that are not part of the protocol: CPU devices for login-node
    smoke tests, and (smoke tests only) a shrunken per-iteration frame count -- a real
    60_000-frame on-policy iteration takes minutes on CPU."""
    out = []
    if cpu:
        out += ["experiment.sampling_device=cpu", "experiment.train_device=cpu"]
    if FRAMES_PER_ITER != REAL_FRAMES_PER_ITER:
        out += [
            f"experiment.on_policy_collected_frames_per_batch={FRAMES_PER_ITER}",
            # frames/iter = n_envs x max_steps (100 for simple_tag): 6_000 -> 60 envs
            f"experiment.on_policy_n_envs_per_worker={FRAMES_PER_ITER // 100}",
            "experiment.on_policy_n_minibatch_iters=3",
        ]
    return out


def run_phase1(switch_frame: int, seed: int, cache: Dict[int, Path], cpu: bool) -> Path:
    """Train phase 1 (shared params) up to switch_frame, reusing the nearest smaller cached
    checkpoint from an earlier evaluation in this campaign (see module docstring).
    Restoring mid-phase-1 is safe because checkpoints carry optimizer state."""
    if switch_frame in cache:
        print(f"[bo] phase 1 cache hit: reusing checkpoint at {switch_frame} frames", flush=True)
        return cache[switch_frame]

    base_frame = max((f for f in cache if f < switch_frame), default=None)
    if base_frame is None:
        restore = "experiment.restore_file=null"
    else:
        print(
            f"[bo] phase 1 cache partial hit: resuming from {base_frame} frames, "
            f"training {switch_frame - base_frame} new frames instead of {switch_frame}",
            flush=True,
        )
        restore = f"experiment.restore_file={cache[base_frame].resolve()}"
    overrides = [
        "experiment.share_policy_params=True",
        restore,
        f"experiment.max_n_frames={switch_frame}",
        # NOT (switch_frame - base_frame): the save trigger is an ABSOLUTE check,
        # total_frames % checkpoint_interval == 0 (experiment.py:617-618).
        f"experiment.checkpoint_interval={switch_frame}",
        f"seed={seed}",
        "experiment.render=False",  # eval videos are ~145 MB each and filled the disk (2026-11-17)
    ] + device_overrides(cpu)

    exp = build_experiment(overrides)
    exp.run()
    ckpt = exp.folder_name / "checkpoints" / f"checkpoint_{switch_frame}.pt"
    if not ckpt.exists():
        raise RuntimeError(f"phase 1 did not write expected checkpoint at {ckpt}")
    cache[switch_frame] = ckpt
    return ckpt


def split_checkpoint_inplace(ckpt_path: Path, out_dir: Path, name: str) -> Path:
    """Multi-group version of the single-group rewrite in the navigation/dispersion
    scripts: expands only SPLIT_GROUP, mirroring split_checkpoint.py --group."""
    out_file = out_dir / name / "checkpoints" / ckpt_path.name
    if out_file.exists():
        # A previous process got this far (e.g. killed mid-phase-2) and left the split
        # checkpoint behind. Reuse it rather than crash on mkdir(exist_ok=False).
        print(f"[bo] split checkpoint already exists, reusing {out_file}", flush=True)
        return out_file

    checkpoint = torch.load(ckpt_path)  # no map_location: keep tensors on their device
    loss_keys = [k for k in checkpoint if k.startswith("loss_")]
    group_order = [k[len("loss_"):] for k in loss_keys]
    if SPLIT_GROUP not in group_order:
        raise RuntimeError(f"group '{SPLIT_GROUP}' not among checkpoint groups {group_order}")
    target_loss_key = f"loss_{SPLIT_GROUP}"
    # loss_<group> key order == Experiment.group_map order == collector module.<i> index
    # (split_checkpoint.py main(), same derivation)
    module_index = group_order.index(SPLIT_GROUP)

    sc._assert_shared(checkpoint[target_loss_key], "actor", target_loss_key)
    checkpoint[target_loss_key], n1 = sc._expand(
        checkpoint[target_loss_key], N_AGENTS, "actor", target_loss_key
    )

    collector_prefix = f"module.{module_index}."
    policy_sd = checkpoint["collector"]["policy_state_dict"]
    sc._assert_shared(
        policy_sd, None, "collector.policy_state_dict", must_start_with=collector_prefix
    )
    checkpoint["collector"]["policy_state_dict"], n2 = sc._expand(
        policy_sd, N_AGENTS, None, "collector.policy_state_dict",
        must_start_with=collector_prefix,
    )

    n3 = 0
    optimizers = checkpoint.get("optimizers")
    if optimizers is not None:
        for opt_key in list(optimizers):
            if not opt_key.startswith(f"{SPLIT_GROUP}/"):
                continue  # other groups' optimizer state is left untouched
            label = f"optimizers[{opt_key}]"
            sc._assert_shared(optimizers[opt_key], "actor", label)
            optimizers[opt_key], n = sc._expand(optimizers[opt_key], N_AGENTS, "actor", label)
            n3 += n

    if n1 == 0 or n2 == 0:
        raise RuntimeError(
            f"split_checkpoint_inplace expanded nothing for loss ({n1}) or collector ({n2}) "
            "-- check key names / group module index"
        )
    if optimizers is not None and n3 == 0:
        raise RuntimeError("optimizer state present but no adversary/ entries were expanded")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_suffix(".pt.tmp")
    torch.save(checkpoint, tmp)
    os.replace(tmp, out_file)  # atomic: a kill mid-save can't leave a truncated checkpoint
    return out_file


def run_phase2(split_ckpt: Path, total_budget: int, seed: int, cpu: bool):
    overrides = [
        "experiment.share_policy_params=False",
        f"experiment.restore_file={split_ckpt.resolve()}",
        f"experiment.max_n_frames={total_budget}",
        "experiment.checkpoint_interval=0",
        f"seed={seed}",
        "experiment.render=False",  # eval videos are ~145 MB each and filled the disk (2026-11-17)
    ] + device_overrides(cpu)
    tracker = ReturnTrackerCallback()
    exp = build_experiment(overrides, callbacks=[tracker])
    exp.run()
    tail = tracker.adversary_history[-TRAIL_ITERS:]
    return float(np.mean(tail)), exp.total_frames, tracker


def evaluate_switch_point(
    switch_frame: int,
    seed: int,
    run_idx: int,
    out_dir: Path,
    total_budget: int,
    phase1_cache: Dict[int, Path],
    cpu: bool,
):
    t0 = time.time()
    name = f"tag_bo_{switch_frame}_run{run_idx}_seed{seed}"
    print(f"[bo] === run {run_idx}: switch_frame={switch_frame} ===", flush=True)

    ckpt = run_phase1(switch_frame, seed, phase1_cache, cpu)
    print(f"[bo] phase 1 done ({time.time()-t0:.0f}s elapsed), checkpoint at {ckpt}", flush=True)

    split_ckpt = split_checkpoint_inplace(ckpt, out_dir, name + "_split")
    print(f"[bo] split checkpoint written to {split_ckpt}", flush=True)

    final_return, final_frames, tracker = run_phase2(split_ckpt, total_budget, seed, cpu)
    dt = time.time() - t0
    mean_return_tail = float(np.mean(tracker.mean_return_history[-TRAIL_ITERS:]))
    print(
        f"[bo] run {run_idx} COMPLETE: switch={switch_frame} "
        f"final_return[adversary](avg last {TRAIL_ITERS})={final_return:.4f} "
        f"(default mean_return over both groups: {mean_return_tail:.4f}) "
        f"total_frames={final_frames} wall={dt:.0f}s",
        flush=True,
    )
    return {
        "switch_frame": switch_frame,
        "seed": seed,
        "prey_ckpt": PREY_CKPT,
        "final_return": final_return,  # adversary per-step reward_mean; the BO objective
        "final_mean_return_both_groups": mean_return_tail,
        "total_frames": final_frames,
        "wall_seconds": dt,
        "return_history": tracker.adversary_history,
        "mean_return_history": tracker.mean_return_history,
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
    parser.add_argument("--cpu", action="store_true", help="sampling/train on CPU (login node)")
    parser.add_argument("--low", type=int, default=60_000)
    parser.add_argument("--high", type=int, default=10_800_000)
    parser.add_argument(
        "--total-budget",
        type=int,
        default=TOTAL_BUDGET,
        help="Fixed frame budget every candidate trains to (multiple of 60_000). Default "
        "12_000_000. Switch points must stay below it.",
    )
    parser.add_argument(
        "--search-high",
        type=int,
        default=None,
        help="Upper limit of the BO-proposed switch points (default: --high). The 3 initial "
        "points still span [--low, --high]; the EI search may go up to --search-high, so it "
        "can extend past the initial design. Must satisfy --high <= --search-high < --total-budget.",
    )
    parser.add_argument("--n-initial", type=int, default=3)
    parser.add_argument("--n-bo", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="results JSON. Required (no default) so a smoke test can never clobber a real one.",
    )
    parser.add_argument(
        "--branches-dir",
        type=Path,
        required=True,
        help="where split checkpoints go. Required (no default), same reason as --out.",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Existing results JSON (same protocol) to warm-start from -- skips the initial "
        "design and reuses those evaluations, then runs --n-bo more EI-guided evaluations. "
        "The phase-1 cache is NOT restored across process restarts. If the previous process "
        "died mid-phase-2 after the split step, the deterministic EI proposal can repeat "
        "that point; the split checkpoint is then reused, but phase 1 still retrains.",
    )
    parser.add_argument(
        "--eval-points",
        type=int,
        nargs="+",
        default=None,
        help="Evaluate exactly these switch frames (multiples of 60_000) and stop -- no BO. "
        "For re-running chosen candidates on other --seed values.",
    )
    parser.add_argument(
        "--prey-freeze-after",
        type=int,
        default=None,
        help="Freeze the prey ('agents') policy after this many frames, in both phases "
        "(PreyFreeze callback). Default: off (full self-play, the original campaigns).",
    )
    parser.add_argument(
        "--prey-ckpt",
        type=Path,
        default=None,
        help="Common prey: BenchMARL checkpoint whose 'agents' actor is loaded and frozen "
        "from frame 0 in both phases (FixedPrey), so every method can share one prey. "
        "Mutually exclusive with --prey-freeze-after. Must be a stock-Mlp checkpoint.",
    )
    args = parser.parse_args()

    global PREY_FREEZE_AFTER, PREY_CKPT
    if args.prey_ckpt is not None and args.prey_freeze_after is not None:
        raise SystemExit("--prey-ckpt and --prey-freeze-after are mutually exclusive")
    if args.prey_ckpt is not None and not args.prey_ckpt.is_file():
        raise SystemExit(f"--prey-ckpt {args.prey_ckpt}: not a file")
    PREY_FREEZE_AFTER = args.prey_freeze_after
    PREY_CKPT = str(args.prey_ckpt.resolve()) if args.prey_ckpt is not None else None
    print(f"[bo] prey freeze after: {PREY_FREEZE_AFTER}, fixed prey ckpt: {PREY_CKPT}", flush=True)

    args.branches_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    if args.smoke_test:
        global FRAMES_PER_ITER
        FRAMES_PER_ITER = 6_000  # 10x smaller iterations so a CPU smoke test is minutes
        low, high, total_budget = 12_000, 48_000, 72_000
        n_initial, n_bo = 2, 1
    else:
        low, high, total_budget = args.low, args.high, args.total_budget
        if total_budget % FRAMES_PER_ITER != 0:
            raise SystemExit(f"--total-budget {total_budget} must be a multiple of {FRAMES_PER_ITER}")
        if not 0 < low < high < total_budget:
            raise SystemExit(f"need 0 < --low {low} < --high {high} < --total-budget {total_budget}")
        n_initial, n_bo = args.n_initial, args.n_bo
    search_high = args.search_high if args.search_high is not None else high
    if args.smoke_test:
        search_high = high
    if not high <= search_high < total_budget or search_high % FRAMES_PER_ITER != 0:
        raise SystemExit(f"--search-high {search_high}: need --high <= it < --total-budget, multiple of {FRAMES_PER_ITER}")
    print(f"[bo] initial design [{low}, {high}], BO search up to {search_high}, budget {total_budget}", flush=True)

    phase1_cache: Dict[int, Path] = {}
    results = []
    run_idx = 0

    if args.eval_points is not None:
        for f in args.eval_points:
            if f % FRAMES_PER_ITER != 0 or not 0 < f <= total_budget:
                raise SystemExit(f"--eval-points {f}: must be a multiple of {FRAMES_PER_ITER} in (0, {total_budget}]")
        for switch_frame in sorted(args.eval_points):  # ascending: maximizes phase-1 cache hits
            r = evaluate_switch_point(
                switch_frame, args.seed, run_idx, args.branches_dir, total_budget,
                phase1_cache, args.cpu,
            )
            results.append(r)
            run_idx += 1
            args.out.write_text(json.dumps(results, indent=2))
        print(f"[bo] DONE. wrote {len(results)} evaluations to {args.out}")
        return

    if args.resume_from is not None:
        results = json.loads(args.resume_from.read_text())
        run_idx = len(results)
        print(f"[bo] resumed {run_idx} evaluations from {args.resume_from}", flush=True)
    else:
        # ---- initial design: evenly spaced across [low, high] ----
        init_fracs = np.linspace(0.0, 1.0, n_initial)
        init_frames = [round_to_grid(low + f * (high - low), low, high) for f in init_fracs]
        for switch_frame in init_frames:
            r = evaluate_switch_point(
                switch_frame, args.seed, run_idx, args.branches_dir, total_budget,
                phase1_cache, args.cpu,
            )
            results.append(r)
            run_idx += 1
            args.out.write_text(json.dumps(results, indent=2))

    # ---- BO-guided evaluations ----
    for _ in range(n_bo):
        observed_frames = [r["switch_frame"] for r in results]
        observed_returns = [r["final_return"] for r in results]
        next_frame, *_ = propose_next(
            observed_frames, observed_returns, low, search_high, min_gap=1.5 * FRAMES_PER_ITER
        )
        print(f"[bo] EI proposes switch_frame={next_frame}", flush=True)
        r = evaluate_switch_point(
            next_frame, args.seed, run_idx, args.branches_dir, total_budget,
            phase1_cache, args.cpu,
        )
        results.append(r)
        run_idx += 1
        args.out.write_text(json.dumps(results, indent=2))

    best = max(results, key=lambda r: r["final_return"])
    print(f"\n[bo] DONE. Best switch_frame={best['switch_frame']} return={best['final_return']:.4f}")
    print(f"[bo] wrote {len(results)} evaluations to {args.out}")


if __name__ == "__main__":
    main()
