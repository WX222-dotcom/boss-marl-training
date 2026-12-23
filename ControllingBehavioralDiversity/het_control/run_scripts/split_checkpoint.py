#  Copyright (c) 2024.
#  ProrokLab (https://www.proroklab.org/)
#  All rights reserved.

"""Turn a parameter-SHARED BenchMARL checkpoint into a parameter-UNSHARED one.

Phase 1 trains with ``experiment.share_policy_params=True``: the actor holds a single
MLP, stored under ``...agent_networks.0...``.  Phase 2 runs with
``share_policy_params=False``: the actor holds ``n_agents`` MLPs, stored under
``...agent_networks.{0..n-1}...``.  This script rewrites a phase-1 checkpoint into that
shape by replicating agent network 0 into every agent slot, so that at the instant of the
switch all agents are still behaving identically and only diverge from the first
post-switch gradient.

What gets rewritten:
  * ``loss_<group>``            -> every ACTOR subtree (live params and target params)
  * ``collector.policy_state_dict`` -> the collection policy (loaded with strict=True by
                                       ``SyncDataCollector.load_state_dict``, so it must
                                       match the new shape or phase 2 dies on load)

What is deliberately left alone:
  * critic / value params and their targets (``share_param_critic`` is unchanged across
    phases, so their structure is already correct)
  * replay buffer contents, collector frame/iter counters, experiment counters

Optimizer state IS part of a BenchMARL checkpoint (``Experiment._optimizers_state_dict``,
keyed by the same dotted parameter names as the loss), so this script expands the actor's
Adam moments into every new agent slot alongside its weights -- Adam does not restart at
the switch. The critic's optimizer state is untouched, same as the critic params.

MULTI-GROUP CHECKPOINTS (e.g. ``simple_tag``'s ``adversary``/``agents`` groups).  A
checkpoint with more than one ``loss_<group>`` entry requires ``--group <name>`` to say
which one to split; the other group(s) are left completely untouched. The group's index
inside ``collector.policy_state_dict``'s ``module.<i>.*`` keys is derived from the order
``loss_<group>`` keys appear in the checkpoint, which matches
``Experiment.group_map.keys()`` order (every group-keyed dict in BenchMARL is built by
iterating that same mapping) -- not hardcoded per task.

DEVICES.  The rewritten checkpoint keeps every tensor on the device it was saved on, so
run this on a GPU node for a GPU-trained checkpoint.  ``value.clone()`` preserves the
device, and the entries this script never touches -- above all the replay buffer storage
-- must come back out exactly as they went in.  See ``--map-location``.

Usage
-----
    python split_checkpoint.py \
        --checkpoint outputs/.../checkpoints/checkpoint_1998000.pt \
        --n-agents 4 \
        --out-dir outputs/branches \
        --name maddpg_dispersion_split_1998000

    # multi-group checkpoint (e.g. simple_tag): --group is required
    python split_checkpoint.py \
        --checkpoint outputs/.../checkpoints/checkpoint_12000000.pt \
        --n-agents 2 --group adversary \
        --out-dir outputs/branches \
        --name tag_ippo_split_adversary_12000000

Then run phase 2 with the printed command.  ``--dry-run`` shows every key that would be
expanded without writing anything.
"""

from __future__ import annotations

import argparse
import re
from collections import OrderedDict
from pathlib import Path

import torch

# matches "<prefix>agent_networks.0.<suffix>"
AGENT_NET_RE = re.compile(r"(?P<prefix>.*\bagent_networks\.)0\.(?P<suffix>.*)")


def _clone(value):
    """Deep-copy one entry of a state dict.

    Parameter entries are tensors; optimizer entries are dicts of tensors and scalars
    (``step``, ``exp_avg``, ``exp_avg_sq``).  Both are replicated per agent, so agent i
    starts the unshared phase with agent 0's weights AND agent 0's Adam moments -- without
    the latter, every agent's optimizer restarts from zero at the switch and the resulting
    burst of oversized updates shows up as a step change in return.
    """
    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, dict):
        return {k: _clone(v) for k, v in value.items()}
    return value


def _expand(
    state_dict: OrderedDict,
    n_agents: int,
    must_contain: str | None,
    label: str,
    verbose: bool = False,
    must_start_with: str | None = None,
) -> tuple[OrderedDict, int]:
    """Replicate ``agent_networks.0.*`` into agent slots 1..n_agents-1.

    Args:
        state_dict: a flat {str: Tensor} mapping.
        n_agents: number of agent networks the phase-2 model expects.
        must_contain: if given, only keys containing this substring are expanded.  Used to
            keep the critic (whose sharing is unchanged) out of the rewrite.
        label: name of the checkpoint entry, for reporting.
        must_start_with: if given, only keys with this PREFIX are expanded. Used to scope
            collector.policy_state_dict to one group's ``module.<i>.`` slot in a multi-group
            checkpoint -- ``must_contain`` (substring) is not safe there, because a group's
            own internal TensorDictSequential nesting can itself contain e.g. ``module.0.``
            *inside* another group's ``module.1.`` path, so a substring check for
            ``"module.0."`` false-matches group 1's keys too.

    Returns:
        (new state dict, number of source keys expanded)
    """
    out = OrderedDict()
    expanded = []
    for key, value in state_dict.items():
        out[key] = value
        match = AGENT_NET_RE.fullmatch(key)
        if match is None:
            continue
        if must_contain is not None and must_contain not in key:
            continue
        if must_start_with is not None and not key.startswith(must_start_with):
            continue
        for i in range(1, n_agents):
            out[f"{match['prefix']}{i}.{match['suffix']}"] = _clone(value)
        expanded.append(key)

    print(f"  {label}: expanded {len(expanded)} tensors into {n_agents} agent slots")
    for key in expanded if verbose else expanded[:2]:
        print(f"    {key}")
    if not verbose and len(expanded) > 2:
        print(f"    ... ({len(expanded) - 2} more, use --dry-run to list all)")
    return out, len(expanded)


def _assert_shared(
    state_dict: OrderedDict,
    must_contain: str | None,
    label: str,
    must_start_with: str | None = None,
) -> None:
    """Refuse to touch a checkpoint that is already unshared."""
    already = [
        key
        for key in state_dict
        if re.search(r"\bagent_networks\.[1-9]\d*\.", key)
        and (must_contain is None or must_contain in key)
        and (must_start_with is None or key.startswith(must_start_with))
    ]
    if already:
        raise SystemExit(
            f"{label} already contains per-agent networks (e.g. {already[0]}).\n"
            "This checkpoint was not produced with share_policy_params=True, "
            "or it has already been split."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--n-agents",
        required=True,
        type=int,
        help="Number of agents in the group (= number of per-agent MLPs in phase 2)",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        type=Path,
        help="Directory that will hold the branch folder",
    )
    parser.add_argument(
        "--name",
        required=True,
        help=(
            "Name of the branch folder. BenchMARL derives the phase-2 experiment name "
            "and log folder from it (experiment.py:491), so give each branch a distinct "
            "one or branches will overwrite each other's checkpoints."
        ),
    )
    parser.add_argument(
        "--actor-key",
        default="actor",
        help="Substring identifying actor subtrees inside loss_<group> (default: actor)",
    )
    parser.add_argument(
        "--group",
        default=None,
        help=(
            "Which agent group to split, e.g. 'adversary' for simple_tag. Required when "
            "the checkpoint has more than one loss_<group> entry; every other group is "
            "left untouched. Optional (and checked for a match) on a single-group "
            "checkpoint."
        ),
    )
    parser.add_argument(
        "--map-location",
        default=None,
        help=(
            "torch.load map_location. LEAVE UNSET for real runs: the default preserves "
            "each tensor's saved device, and a GPU-trained checkpoint must stay on cuda. "
            "Forcing 'cpu' here silently moves the replay buffer storage to the CPU, and "
            "phase 2 then dies at the first buffer extend with 'Expected all tensors to "
            "be on the same device' -- a CPU-only smoke test cannot catch it. Only pass "
            "'cpu' when inspecting a checkpoint with --dry-run on a machine without a GPU."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.n_agents < 2:
        raise SystemExit("--n-agents must be >= 2 for a split to mean anything")

    try:
        checkpoint = torch.load(args.checkpoint, map_location=args.map_location)
    except RuntimeError as err:
        if "CUDA" in str(err) or "cuda" in str(err):
            raise SystemExit(
                f"{err}\n\n"
                "This checkpoint holds cuda tensors and there is no GPU here. Split it on "
                "a GPU node -- do NOT pass --map-location=cpu to work around this, or the "
                "branch will be written entirely on the CPU and phase 2 will crash on its "
                "first replay-buffer extend."
            ) from err
        raise

    loss_keys = [key for key in checkpoint if key.startswith("loss_")]
    if not loss_keys:
        raise SystemExit(f"No loss_* entry in {args.checkpoint} -- not a BenchMARL checkpoint?")

    # Order of loss_<group> keys == order Experiment.group_map.keys() was iterated in when
    # the checkpoint was built (every group-keyed dict in experiment.py, including the
    # policies making up collector.policy_state_dict's module.<i>.* entries, is built by
    # iterating that same mapping) -- so this order doubles as the collector's module index
    # for each group, with no per-task hardcoding.
    group_order = [key[len("loss_"):] for key in loss_keys]

    if len(loss_keys) > 1:
        if args.group is None:
            raise SystemExit(
                f"Checkpoint has multiple agent groups ({group_order}). Pass --group "
                "<name> to say which one to split; every other group is left untouched."
            )
        if args.group not in group_order:
            raise SystemExit(f"--group '{args.group}' not among {group_order}")
        target_loss_key = f"loss_{args.group}"
        module_index = group_order.index(args.group)
    else:
        if args.group is not None and args.group != group_order[0]:
            raise SystemExit(f"--group '{args.group}' does not match the checkpoint's only group '{group_order[0]}'")
        target_loss_key = loss_keys[0]
        module_index = None  # single group: no module.<i>. prefix filter needed

    print(f"Reading {args.checkpoint}")
    print(f"  frames={checkpoint['state']['total_frames']} "
          f"iters={checkpoint['state']['n_iters_performed']}")
    if len(loss_keys) > 1:
        print(f"  groups={group_order}, splitting '{args.group}' (module index {module_index}), "
              f"leaving the rest untouched")

    total_expanded = 0

    _assert_shared(checkpoint[target_loss_key], args.actor_key, target_loss_key)
    checkpoint[target_loss_key], n = _expand(
        checkpoint[target_loss_key], args.n_agents, args.actor_key, target_loss_key, args.dry_run
    )
    total_expanded += n

    policy_sd = checkpoint["collector"]["policy_state_dict"]
    collector_prefix = f"module.{module_index}." if module_index is not None else None
    _assert_shared(policy_sd, None, "collector.policy_state_dict", must_start_with=collector_prefix)
    checkpoint["collector"]["policy_state_dict"], n = _expand(
        policy_sd, args.n_agents, None, "collector.policy_state_dict", args.dry_run,
        must_start_with=collector_prefix,
    )
    total_expanded += n

    # Optimizer state, keyed by "<group>/<loss_name>" then the same dotted parameter names
    # as the loss (see Experiment._optimizers_state_dict), so the actor's Adam moments
    # follow its weights into every agent slot. The critic optimizer is filtered out by
    # --actor-key, exactly like the critic parameters: share_param_critic is unchanged by
    # the split. Other groups' optimizer entries are skipped entirely by the group prefix.
    optimizers = checkpoint.get("optimizers")
    if optimizers is None:
        print(
            "  optimizers: ABSENT -- this checkpoint predates optimizer-state\n"
            "    checkpointing. Phase 2 will restart Adam from zero, which produces a step\n"
            "    change in return at the switch that is NOT caused by the split. Re-run\n"
            "    phase 1 with the patched BenchMARL to remove the artifact."
        )
    else:
        group_prefix = f"{args.group}/" if len(loss_keys) > 1 else None
        for opt_key in list(optimizers):
            if group_prefix is not None and not opt_key.startswith(group_prefix):
                continue
            label = f"optimizers[{opt_key}]"
            _assert_shared(optimizers[opt_key], args.actor_key, label)
            optimizers[opt_key], n = _expand(
                optimizers[opt_key], args.n_agents, args.actor_key, label, args.dry_run
            )
            total_expanded += n

    if total_expanded == 0:
        raise SystemExit(
            "Nothing was expanded. Either the policy is not a MultiAgentMLP-based model, "
            f"or --actor-key='{args.actor_key}' does not appear in the actor's keys. "
            "Re-run with --dry-run after checking the key names."
        )

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return

    branch_folder = args.out_dir / args.name
    checkpoint_folder = branch_folder / "checkpoints"
    checkpoint_folder.mkdir(parents=True, exist_ok=False)
    out_file = checkpoint_folder / args.checkpoint.name
    torch.save(checkpoint, out_file)

    print(f"\nWrote {out_file}")
    print("\nRun phase 2 with:\n")
    print(
        "  python run_split.py --config-name=<your_split_config> \\\n"
        "      experiment.share_policy_params=False \\\n"
        f"      experiment.restore_file={out_file.resolve()} \\\n"
        "      experiment.max_n_frames=<full budget, e.g. 10_000_000>\n"
    )
    print(
        "For the paired no-split control arm, restore the ORIGINAL (unsplit) checkpoint "
        "with experiment.share_policy_params=True instead."
    )


if __name__ == "__main__":
    main()
