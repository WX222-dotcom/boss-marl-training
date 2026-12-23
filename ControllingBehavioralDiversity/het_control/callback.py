#  Copyright (c) 2024.
#  ProrokLab (https://www.proroklab.org/)
#  All rights reserved.

from typing import List

import torch
from tensordict import TensorDictBase, TensorDict

from benchmarl.experiment.callback import Callback
from het_control.models.het_control_mlp_empirical import HetControlMlpEmpirical
from het_control.snd import compute_behavioral_distance
from het_control.utils import overflowing_logits_norm


def get_het_model(policy):
    model = policy.module[0]
    while not isinstance(model, HetControlMlpEmpirical):
        model = model[0]
    return model


class SndCallback(Callback):
    """
    Callback used to compute SND during evaluations
    """

    def on_evaluation_end(self, rollouts: List[TensorDictBase]):
        for group in self.experiment.group_map.keys():
            if not len(self.experiment.group_map[group]) > 1:
                # If agent group has 1 agent
                continue
            policy = self.experiment.group_policies[group]
            # Cat observations over time
            obs = torch.cat(
                [rollout.select((group, "observation")) for rollout in rollouts], dim=0
            )  # tensor of shape [*batch_size, n_agents, n_features]
            model = get_het_model(policy)
            agent_actions = []
            # Compute actions that each agent would take in this obs
            for i in range(model.n_agents):
                agent_actions.append(
                    model._forward(obs, agent_index=i, compute_estimate=False).get(
                        model.out_key
                    )
                )
            # Compute SND
            distance = compute_behavioral_distance(agent_actions, just_mean=True)
            self.experiment.logger.log(
                {f"eval/{group}/snd": distance.mean().item()},
                step=self.experiment.n_iters_performed,
            )


class PlainMlpSndCallback(Callback):
    """
    SND for a stock (non-DiCo) ``MultiAgentMLP`` policy, e.g. BOSS / NoPS runs, computed
    at every evaluation from the live policy -- no checkpoint needed.

    Each agent's network is applied to the *same* observations (every agent's own
    observation slice, taken from the evaluation rollouts), exactly like ``SndCallback``
    does for the DiCo model, and the pairwise distances go through
    ``compute_behavioral_distance(just_mean=True)``. With ``share_params=True`` there is a
    single network, so SND is 0 by construction (logged as 0.0).

    Logs ``eval/<group>/snd`` like ``SndCallback`` and keeps ``self.history`` as a list
    of ``(total_frames, snd)`` so a runner can write it to its own JSON (wandb is
    unreliable across checkpoint restores, see the step-collision note).
    """

    def __init__(self):
        super().__init__()
        self.history = []

    @torch.no_grad()
    def on_evaluation_end(self, rollouts: List[TensorDictBase]):
        from torchrl.modules.models.multiagent import MultiAgentMLP

        for group in self.experiment.group_map.keys():
            n_agents = len(self.experiment.group_map[group])
            if n_agents <= 1:
                continue
            policy = self.experiment.group_policies[group]
            mlps = [m for m in policy.modules() if isinstance(m, MultiAgentMLP)]
            if len(mlps) != 1:
                raise RuntimeError(
                    f"PlainMlpSndCallback expects exactly one MultiAgentMLP in the "
                    f"'{group}' policy, found {len(mlps)}"
                )
            mlp = mlps[0]
            if mlp.share_params:
                snd = 0.0
            else:
                if mlp.centralised:
                    raise NotImplementedError("centralised policy MLP not supported")
                obs = torch.cat(
                    [r.select((group, "observation"))[(group, "observation")] for r in rollouts],
                    dim=0,
                )  # [*batch, n_agents, n_features]
                device = next(mlp.parameters()).device
                obs = obs.to(device)
                agent_actions = [
                    net(obs[..., i, :]) for i, net in enumerate(mlp.agent_networks)
                ]
                # Stochastic policies (e.g. IPPO) output [loc, scale-logits]: keep only
                # loc, matching DiCo's just_mean=True on mean-only outputs. Detected by
                # the output width being twice the action dimension.
                action_dim = self.experiment.action_spec[group, "action"].shape[-1]
                if mlp.n_agent_outputs == 2 * action_dim:
                    agent_actions = [a.chunk(2, -1)[0] for a in agent_actions]
                elif mlp.n_agent_outputs != action_dim:
                    raise RuntimeError(
                        f"unexpected MLP output width {mlp.n_agent_outputs} for action dim {action_dim}"
                    )
                snd = compute_behavioral_distance(agent_actions, just_mean=True).mean().item()
            self.history.append((int(self.experiment.total_frames), snd))
            self.experiment.logger.log(
                {f"eval/{group}/snd": snd},
                step=self.experiment.n_iters_performed,
            )


class NormLoggerCallback(Callback):
    """
    Callback to log some training metrics
    """

    def on_batch_collected(self, batch: TensorDictBase):
        for group in self.experiment.group_map.keys():
            keys_to_norm = [
                (group, "f"),
                (group, "g"),
                (group, "fdivg"),
                (group, "logits"),
                (group, "observation"),
                (group, "out_loc_norm"),
                (group, "estimated_snd"),
                (group, "scaling_ratio"),
            ]
            to_log = {}

            for key in keys_to_norm:
                value = batch.get(key, None)
                if value is not None:
                    to_log.update(
                        {"/".join(("collection",) + key): torch.mean(value).item()}
                    )
            self.experiment.logger.log(
                to_log,
                step=self.experiment.n_iters_performed,
            )


class TagCurriculum(Callback):
    """
    Tag curriculum used to freeze the green agents' policies during training
    """

    def __init__(
        self,
        simple_tag_freeze_policy_after_frames,
        simple_tag_freeze_policy,
        prey_unsquashed=False,
    ):
        super().__init__()
        self.n_frames_train = simple_tag_freeze_policy_after_frames
        self.simple_tag_freeze_policy = simple_tag_freeze_policy
        self.activated = not simple_tag_freeze_policy
        # Train the prey with a raw (unsquashed) loc, i.e. process_shared=False on the PREY's
        # model only, so that its weights define the same function as a stock-Mlp prey and can
        # be used as a common prey by the other methods (see FixedPrey). Adversaries unchanged.
        self.prey_unsquashed = prey_unsquashed

    def on_setup(self):
        # Log params
        self.experiment.logger.log_hparams(
            simple_tag_freeze_policy_after_frames=self.n_frames_train,
            simple_tag_freeze_policy=self.simple_tag_freeze_policy,
        )
        # Make agent group homogeneous
        policy = self.experiment.group_policies["agents"]
        model = get_het_model(policy)
        # Set the desired SND of the green agent team to 0
        # This is not important as the green agent team is composed of 1 agent
        model.desired_snd[:] = 0
        if self.prey_unsquashed:
            model.process_shared = False
            self.experiment.logger.log_hparams(simple_tag_prey_unsquashed=True)

    def on_batch_collected(self, batch: TensorDictBase):
        if (
            self.experiment.total_frames >= self.n_frames_train
            and not self.activated
            and self.simple_tag_freeze_policy
        ):
            del self.experiment.train_group_map["agents"]
            self.activated = True


class PreyFreeze(Callback):
    """
    Freeze the simple_tag prey ("agents" group) after a given number of frames, for the
    stock-Mlp shared-then-split runs (FuPS / NoPS / BOSS). Same mechanism as
    TagCurriculum (drop the group from train_group_map; it keeps acting, it just stops
    training) but without its DiCo-specific on_setup (get_het_model / desired_snd), which
    fails on a plain Mlp policy. Holds no checkpoint state: after a restore total_frames is
    already past the threshold (if it was passed), so it re-freezes on the first batch.
    """

    PREY_GROUP = "agents"

    def __init__(self, freeze_after_frames: int):
        super().__init__()
        self.freeze_after_frames = freeze_after_frames
        self.activated = False

    def on_setup(self):
        self.experiment.logger.log_hparams(
            simple_tag_freeze_policy_after_frames=self.freeze_after_frames,
            simple_tag_freeze_policy=True,
        )
        if self.PREY_GROUP not in self.experiment.train_group_map:
            raise RuntimeError(
                f"PreyFreeze expects a '{self.PREY_GROUP}' group, found "
                f"{list(self.experiment.train_group_map)}"
            )

    def on_batch_collected(self, batch: TensorDictBase):
        if (
            not self.activated
            and self.experiment.total_frames >= self.freeze_after_frames
        ):
            del self.experiment.train_group_map[self.PREY_GROUP]
            self.activated = True
            print(
                f"[PreyFreeze] prey frozen at total_frames={self.experiment.total_frames}",
                flush=True,
            )


class FixedPrey(Callback):
    """
    Common prey for cross-method comparison on simple_tag: load the prey ("agents" group)
    actor from one fixed BenchMARL checkpoint and never train it (group removed from
    train_group_map from the start). Every method (FuPS / NoPS / BOSS) is given the same
    checkpoint file, so the prey is identical by construction; the weight hash is logged
    as an hparam and printed so this can be verified from the logs.

    Only the prey *actor* is taken (``loss_agents`` -> ``actor_params.*``); critic, buffer,
    optimizer and counters of the source run are ignored. The key sets must match exactly,
    so a prey from a different architecture raises instead of loading partially. A stock Mlp
    prey and DiCo's HetControlMlpEmpirical prey (desired_snd=0, only ``shared_mlp`` acts) are
    interchangeable as source or destination via the canonical-key mapping in ``_canon``.

    Restores (BOSS phase 2) already contain this prey, so nothing changes there; the hash
    is re-checked on the first collected batch (after any restore) to prove it.
    """

    PREY_GROUP = "agents"
    PREFIX = "actor_params."

    def __init__(self, ckpt_path: str):
        super().__init__()
        self.ckpt_path = str(ckpt_path)
        self.hash = None

    @classmethod
    def _canon(cls, key: str):
        """
        Canonical name of an actor tensor, or None if it does not define the prey's function.
        A stock Mlp prey (``...mlp.agent_networks...``) and DiCo's ``shared_mlp`` are the same
        network; DiCo's ``agent_mlps`` deviation net is multiplied by scaling_ratio=0 for a
        desired_snd=0 prey, and desired/estimated_snd are buffers -> all skipped.
        """
        name = key[len(cls.PREFIX):]
        if name.split(".")[-1].startswith("__"):
            return None
        if ".agent_mlps." in name or name.endswith(("desired_snd", "estimated_snd")):
            return None
        return name.replace(".shared_mlp.", ".mlp.")

    def _canon_dict(self, items):
        out = {}
        for k, v in items:
            if k.startswith(self.PREFIX):
                c = self._canon(k)
                if c is not None:
                    out[c] = v
        return out

    def _actor_hash(self) -> str:
        import hashlib

        loss = self.experiment.losses[self.PREY_GROUP]
        h = hashlib.sha256()
        for c, v in sorted(self._canon_dict(loss.state_dict().items()).items()):
            h.update(c.encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()[:16]

    def on_setup(self):
        import torch

        if self.PREY_GROUP not in self.experiment.train_group_map:
            raise RuntimeError(f"FixedPrey expects a '{self.PREY_GROUP}' group")
        ckpt = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        raw = ckpt[f"loss_{self.PREY_GROUP}"]
        if any(".shared_mlp." in k for k in raw) and not (
            ckpt.get("prey_meta", {}).get("unsquashed") is True
        ):
            raise RuntimeError(
                "FixedPrey: source is a DiCo-model prey (shared_mlp.*) not marked as trained "
                "unsquashed (process_shared=False on the prey). With the squash on, the same "
                "weights give a different action than a stock-Mlp prey. Use a stock-Mlp "
                "checkpoint, or a prey file made by make_prey_file.py --unsquashed from a run "
                "with simple_tag_prey_unsquashed=True."
            )
        src = self._canon_dict(raw.items())
        loss = self.experiment.losses[self.PREY_GROUP]
        flat = dict(loss.actor_params.flatten_keys(".").items())
        dst = {}  # canonical name -> live parameter tensor
        for k, v in flat.items():
            c = self._canon(self.PREFIX + k)
            if c is not None:
                dst[c] = v
        if set(src) != set(dst):
            raise RuntimeError(
                "FixedPrey: prey checkpoint architecture differs from this run's prey.\n"
                f"  only in checkpoint: {sorted(set(src) - set(dst))}\n"
                f"  only in this run:   {sorted(set(dst) - set(src))}"
            )
        # In-place copy into the live actor params (the same tensors the collector's policy
        # uses); the loss's own load_state_dict wants every param set, critic included.
        with torch.no_grad():
            for c, v in src.items():
                dst[c].copy_(v)
            # DiCo prey: no deviation net contribution (scaling_ratio=0), whatever the CLI says.
            # The stock-Mlp prey feeds raw loc to the TanhNormal head, while DiCo's model squashes
            # the shared loc first (process_shared=True) -> same weights, different action. Turn
            # the squash off on the PREY's model instance only (adversaries keep DiCo as is).
            for m in self.experiment.group_policies[self.PREY_GROUP].modules():
                if hasattr(m, "process_shared") and hasattr(m, "shared_mlp"):
                    m.process_shared = False
            for k, v in flat.items():
                if k.endswith("desired_snd"):
                    v.zero_()
        self.hash = self._actor_hash()
        # Frozen from frame 0: keeps acting, never trains.
        del self.experiment.train_group_map[self.PREY_GROUP]
        self.experiment.logger.log_hparams(
            simple_tag_prey_ckpt=self.ckpt_path, simple_tag_prey_hash=self.hash
        )
        print(f"[FixedPrey] prey loaded from {self.ckpt_path} hash={self.hash}", flush=True)

    def on_batch_collected(self, batch: TensorDictBase):
        if self.hash is not None:
            now = self._actor_hash()
            assert now == self.hash, f"prey changed: {self.hash} -> {now}"
            self.hash = None  # check once (after any restore); frozen group is not trained
            print(f"[FixedPrey] verified prey hash={now} on first batch", flush=True)


class ActionSpaceLoss(Callback):
    """
    Loss to disincentivize actions outside of the space
    """

    def __init__(self, use_action_loss, action_loss_lr):
        super().__init__()
        self.opt_dict = {}
        self.use_action_loss = use_action_loss
        self.action_loss_lr = action_loss_lr

    def on_setup(self):
        # Log params
        self.experiment.logger.log_hparams(
            use_action_loss=self.use_action_loss, action_loss_lr=self.action_loss_lr
        )

    def on_train_step(self, batch: TensorDictBase, group: str) -> TensorDictBase:
        if not self.use_action_loss:
            return
        policy = self.experiment.group_policies[group]
        model = get_het_model(policy)
        if group not in self.opt_dict:
            self.opt_dict[group] = torch.optim.Adam(
                model.parameters(), lr=self.action_loss_lr
            )
        opt = self.opt_dict[group]
        loss = self.action_space_loss(group, model, batch)
        loss_td = TensorDict({"loss_action_space": loss}, [])

        loss.backward()

        grad_norm = self.experiment._grad_clip(opt)
        loss_td.set(
            f"grad_norm_action_space",
            torch.tensor(grad_norm, device=self.experiment.config.train_device),
        )

        opt.step()
        opt.zero_grad()

        return loss_td

    def action_space_loss(self, group, model, batch):
        logits = model._forward(
            batch.select(*model.in_keys), compute_estimate=True, update_estimate=False
        ).get(
            model.out_key
        )  # Compute logits from batch
        if model.probabilistic:
            logits, _ = torch.chunk(logits, 2, dim=-1)
        out_loc_norm = overflowing_logits_norm(
            logits, self.experiment.action_spec[group, "action"]
        )  # Compute how much they overflow outside the action space bounds

        # Penalise the maximum overflow over the agents
        max_overflowing_logits_norm = out_loc_norm.max(dim=-1)[0]

        loss = max_overflowing_logits_norm.pow(2).mean()
        return loss
