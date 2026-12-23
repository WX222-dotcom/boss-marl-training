"""Quick experiment: does gradient conflict between the two navigation/IPPO agents'
actor gradients track anything about the reward trend during ordinary shared-parameter
training?

Method note -- follows the same hook design already validated in
analyze_futile_neurons.py (GradPS futile-neuron check on MADDPG/dispersion), but computed
LIVE during training via a Callback instead of post-hoc on saved checkpoints, since no
navigation checkpoints exist yet at this point in the tree.

For IPPO the critic is per-agent already in this config (share_param_critic=False, see
navigation_ippo_split_config.yaml), so there's no critic-broadcast trap to avoid here --
but we still hook the ACTOR's first-layer pre-activation rather than reading the pooled
parameter gradient, because with share_policy_params=True there is only one physical
weight tensor: the pooled gradient on it is already the SUM over both agents, and the
whole point is to see the two agents' contributions before they get summed.

Timing hook: Callback.on_train_step(subdata, group) fires (experiment.py _optimizer_loop)
strictly AFTER that minibatch's real loss.backward() / optimizer.step() / zero_grad()
already completed, using the SAME subdata. So recomputing the loss here and backpropping
again is a fully independent computation -- it can't perturb the real training step, and
zero_grad() afterward leaves things clean for the next step.

Usage:
    python measure_grad_conflict_navigation.py [--max-n-frames N] [--out FILE.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from tensordict import TensorDict, TensorDictBase

from benchmarl.experiment.callback import Callback
from benchmarl.experiment.experiment import Experiment
from benchmarl.hydra_config import (
    load_algorithm_config_from_hydra,
    load_experiment_config_from_hydra,
    load_model_config_from_hydra,
    load_task_config_from_hydra,
)

CONF_DIR = str(Path(__file__).resolve().parent.parent / "conf")


class GradConflictCallback(Callback):
    """Logs, once per iteration, the cosine similarity between the two agents'
    accumulated actor-gradient vectors on the shared first-layer pre-activation
    (Def. 2 of Qin et al. ICML'25's GradPS, evaluated live instead of post-hoc)."""

    def __init__(self):
        super().__init__()
        self.records = []
        self._captured = {}
        self._handle = None
        self._group = None
        self._step_sims = []

    def on_setup(self):
        (self._group,) = self.experiment.group_map.keys()
        loss = self.experiment.losses[self._group]
        first_linear = None
        for name, m in loss.actor.named_modules():
            if name.endswith("mlp.agent_networks.0.0") and isinstance(
                m, torch.nn.Linear
            ):
                first_linear = m
                break
        if first_linear is None:
            raise RuntimeError(
                "Could not find shared actor's first-layer nn.Linear "
                "(expected a module path ending in mlp.agent_networks.0.0)"
            )
        print(
            f"[grad-conflict] hooked {first_linear} "
            f"({first_linear.in_features}->{first_linear.out_features})",
            flush=True,
        )

        def _hook(module, inputs, output):
            output.retain_grad()
            self._captured["preact"] = output

        self._handle = first_linear.register_forward_hook(_hook)

    def on_train_step(self, subdata: TensorDictBase, group: str) -> TensorDictBase:
        if group != self._group:
            return None
        loss_module = self.experiment.losses[group]
        loss_vals = loss_module(subdata)
        loss_vals = self.experiment.algorithm.process_loss_vals(group, loss_vals)
        actor_loss = loss_vals["loss_objective"]

        loss_module.zero_grad(set_to_none=True)
        actor_loss.backward()

        preact = self._captured["preact"]  # (*batch, n_agents, n_neurons)
        grad = preact.grad
        n_agents, n_neurons = grad.shape[-2], grad.shape[-1]
        flat = grad.reshape(-1, n_agents, n_neurons)
        per_agent = flat.sum(dim=0)  # (n_agents, n_neurons), accumulated over the batch

        sims = []
        for i in range(n_agents):
            for j in range(i + 1, n_agents):
                sims.append(
                    torch.nn.functional.cosine_similarity(
                        per_agent[i], per_agent[j], dim=0
                    ).item()
                )
        mean_sim = sum(sims) / len(sims)
        self._step_sims.append(mean_sim)

        loss_module.zero_grad(set_to_none=True)
        return None

    def on_train_end(self, training_td: TensorDictBase, group: str):
        if group != self._group or not self._step_sims:
            return
        avg_sim = sum(self._step_sims) / len(self._step_sims)
        self.records.append(
            {
                "iter": self.experiment.n_iters_performed,
                "frames": self.experiment.total_frames,
                "mean_return": float(self.experiment.mean_return),
                "grad_cos_sim": avg_sim,
                "grad_conflict": 1.0 - avg_sim,
                "n_minibatch_steps": len(self._step_sims),
            }
        )
        print(
            f"[grad-conflict] iter {self.experiment.n_iters_performed:>3} "
            f"frames {self.experiment.total_frames:>9} "
            f"return {self.experiment.mean_return:+.4f} "
            f"cos_sim {avg_sim:+.4f}",
            flush=True,
        )
        self._step_sims = []


def build_experiment(max_n_frames: int, seed: int, callbacks) -> Experiment:
    with initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg = compose(
            config_name="navigation_ippo_split_config",
            overrides=[
                "experiment.sampling_device=cpu",
                "experiment.train_device=cpu",
                "experiment.loggers=[]",
                "experiment.create_json=False",
                "experiment.restore_file=null",
                f"experiment.max_n_frames={max_n_frames}",
                f"experiment.checkpoint_interval={max_n_frames}",
                f"seed={seed}",
            ],
        )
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
        callbacks=callbacks,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--max-n-frames",
        type=int,
        default=2_040_000,
        help="Must be a multiple of 60_000 (navigation's on-policy frames/iteration). "
        "Default = the full shared phase 1 up to this config's switch point (34 iters).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "gradps_results" / "navigation_grad_conflict.json",
    )
    args = parser.parse_args()

    callback = GradConflictCallback()
    experiment = build_experiment(args.max_n_frames, args.seed, [callback])
    experiment.run()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(callback.records, indent=2))
    print(f"\nwrote {len(callback.records)} records to {args.out}")


if __name__ == "__main__":
    main()
