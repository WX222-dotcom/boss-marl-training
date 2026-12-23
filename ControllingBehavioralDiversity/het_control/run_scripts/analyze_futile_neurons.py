"""Test the GradPS "futile neuron" hypothesis (Qin et al., ICML 2025) against our own
shared-phase MADDPG/dispersion checkpoints.

For each phase-1 checkpoint (real actor+critic weights, real 1M-transition replay
buffer -- no synthetic data, no new training), sample real minibatches and compute the
paper's own Neuron Gradient Efficiency (Def. 4) / futile-neuron fraction (Def. 5, alpha
= 0.2) and pairwise Neuron Gradient Conflict (Def. 3) for the shared actor's first FC
layer (256 neurons).

METHOD NOTE -- the critic-output trap. With share_param_critic=True and this task's
global-state critic, DDPGLoss's state_action_value comes out shaped (*batch, n_agents,
1) but is a SINGLE joint Q(s, joint_action) broadcast across the agent dim, not an
independent per-agent value. Slicing per-agent loss out of that broadcast output and
differentiating gives IDENTICAL gradients for every agent (NGE == 1.0 on every neuron --
a broadcast artifact, not a finding). Instead we hook the ACTOR's own first-layer
pre-activation tensor, shape (batch, n_agents, 256): each agent's own observation goes
through the shared weight matrix as a genuinely separate agent-indexed forward pass, so
d(total_loss)/d(preactivation) decomposes correctly by agent regardless of what the
critic does downstream, via ONE backward call on the real DDPGLoss.loss_actor scalar (no
per-agent forward/backward loop needed).

We build the Experiment fresh (restore_file=null) and load the checkpoint's loss/buffer
state dicts manually with torch.load(..., map_location="cpu") -- this sidesteps
Experiment's own restore path entirely (which calls torch.load with no map_location and
dies on a CUDA-trained checkpoint on a CPU-only node) without needing to monkeypatch
torch.load globally. Safe because this is read-only analysis: we never write the
checkpoint back out, unlike split_checkpoint.py's real phase-2 restores.

Usage:
    python analyze_futile_neurons.py --run-dir <phase1_run>/checkpoints \
        --frames 600000 1200000 1800000 2400000 3000000 3600000 4200000 4800000 \
        --n-batches 20 --seed 0 --out results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir

from benchmarl.hydra_config import load_experiment_from_hydra

CONF_DIR = str(Path(__file__).resolve().parent.parent / "conf")


def build_experiment(seed: int):
    with initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg = compose(
            config_name="dispersion_maddpg_split_config",
            overrides=[
                "experiment.sampling_device=cpu",
                "experiment.train_device=cpu",
                "experiment.loggers=[]",
                "experiment.create_json=False",
                "experiment.restore_file=null",
                f"seed={seed}",
            ],
        )
    return load_experiment_from_hydra(cfg, task_name="vmas/dispersion")


def analyze_checkpoint(experiment, ckpt_path: Path, n_batches: int, alpha: float):
    (group,) = experiment.group_map.keys()
    n_agents = len(experiment.group_map[group])
    loss = experiment.losses[group]
    buffer = experiment.replay_buffers[group]

    ckpt = torch.load(ckpt_path, map_location="cpu")
    loss.load_state_dict(ckpt[f"loss_{group}"])
    buffer.load_state_dict(ckpt[f"buffer_{group}"])

    first_linear = None
    for name, m in loss.actor_network.named_modules():
        if name.endswith("mlp.agent_networks.0.0") and isinstance(m, torch.nn.Linear):
            first_linear = m
            break
    if first_linear is None:
        raise SystemExit("Could not find the first-layer nn.Linear submodule to hook")
    n_neurons = first_linear.out_features

    captured = {}

    def _hook(module, inputs, output):
        output.retain_grad()
        captured["preact"] = output

    handle = first_linear.register_forward_hook(_hook)

    phi_signed = torch.zeros(n_batches, n_agents, n_neurons)
    try:
        for t in range(n_batches):
            subdata = buffer.sample()
            loss_actor, _ = loss.loss_actor(subdata)
            loss.zero_grad(set_to_none=True)
            loss_actor.backward()
            preact = captured["preact"]  # (batch, n_agents, n_neurons)
            assert preact.grad.shape[-2:] == (n_agents, n_neurons), preact.grad.shape
            # Def. 2: accumulated (summed) gradient over the period's batch, per agent,
            # per neuron.
            phi_signed[t] = preact.grad.sum(dim=0)
    finally:
        handle.remove()

    # Def. 4: NGE per neuron, averaged over the T sampled batches ("periods").
    sum_i = phi_signed.sum(dim=1)  # (T, n_neurons)
    abs_sum_i = phi_signed.abs().sum(dim=1)  # (T, n_neurons)
    nge = (sum_i.abs() / abs_sum_i.clamp_min(1e-12)).mean(dim=0)  # (n_neurons,)
    futile_mask = nge < alpha

    # Def. 3: NGC per agent pair, summed over periods, averaged over neurons (paper's
    # Fig. 3 / Fig. 11 table).
    ngc_table = torch.zeros(n_agents, n_agents)
    for i in range(n_agents):
        for j in range(n_agents):
            if i == j:
                continue
            cij = (
                phi_signed[:, i].abs() + phi_signed[:, j].abs()
                - (phi_signed[:, i] + phi_signed[:, j]).abs()
            )
            ngc_table[i, j] = cij.sum(dim=0).mean()

    return {
        "checkpoint": str(ckpt_path),
        "frames": ckpt["state"]["total_frames"],
        "n_iters": ckpt["state"]["n_iters_performed"],
        "mean_return_at_ckpt": ckpt["state"]["mean_return"],
        "n_agents": n_agents,
        "n_neurons": n_neurons,
        "n_batches": n_batches,
        "alpha": alpha,
        "mean_nge": nge.mean().item(),
        "median_nge": nge.median().item(),
        "futile_frac": futile_mask.float().mean().item(),
        "n_futile": int(futile_mask.sum().item()),
        "ngc_agent_pair_table": ngc_table.tolist(),
        "ngc_mean_offdiag": (ngc_table.sum() / (n_agents * (n_agents - 1))).item(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path, help="phase-1 run's checkpoints/ dir")
    parser.add_argument("--frames", type=int, nargs="+", required=True)
    parser.add_argument("--n-batches", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=0.2, help="futile-neuron threshold (paper default)")
    parser.add_argument("--seed", type=int, default=0, help="sampling seed for reproducibility")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    experiment = build_experiment(args.seed)

    results = []
    for frames in args.frames:
        ckpt_path = args.run_dir / f"checkpoint_{frames}.pt"
        print(f"=== analyzing {ckpt_path} ===", flush=True)
        r = analyze_checkpoint(experiment, ckpt_path, args.n_batches, args.alpha)
        print(r, flush=True)
        results.append(r)

    args.out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
