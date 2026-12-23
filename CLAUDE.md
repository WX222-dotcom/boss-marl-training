# projects-v2 — multi-agent RL workspace

Research workspace for multi-agent RL experiments built on BenchMARL + TorchRL + VMAS,
originating from the DiCo paper repo (`ControllingBehavioralDiversity`, "Controlling
Behavioral Diversity in Multi-Agent Reinforcement Learning").

## Environment

```
PY=/users/6/xingx023/.conda/envs/dico2/bin/python     # python 3.9.10, torch 2.5.1
```

There is **no GPU on the login node** (`torch.cuda.is_available() == False`); real runs
go through srun/sbatch. The configs default to `sampling_device/train_device: cuda`, so
interactive tests need `experiment.sampling_device=cpu experiment.train_device=cpu`.

## Package resolution (resolved 2026-08-11)

The conda env's editable installs point at `~/projects`, which is now a **symlink to
`~/projects-v2`**, so this tree is the live one — editing library code here takes effect:

```
~/projects            -> /users/6/xingx023/projects-v2      (symlink)
~/projects-v1-archive                                        (the previous tree)
```

All five packages (`benchmarl`, `het_control`, `torchrl`, `tensordict`, `vmas`) resolve
into `projects-v2`. Log paths and the pip metadata still say `projects/...`; that is the
symlink, not a second tree.

`~/projects-v1-archive/BenchMARL` carries local edits marked `# added by Wen` that this
tree does **not** have, and which are therefore no longer active:

- `experiment/experiment.py` — `ExperimentConfig.n_iters_param_save` / `.param_load_file`,
  plus a block that `torch.save`s the policy `MultiAgentMLP` into `<folder>/mlp_params/`
  while parameters are shared
- `algorithms/maddpg.py`, `algorithms/ippo.py` — when `share_policy_params == False`, load
  `param_load_file` into every agent network at actor construction time
- `conf/experiment/base_experiment.yaml` — `share_policy_params` default flipped to `False`
- `models/mlp.py` — a debug print

The archive also holds `run_*_same.py` scripts, `conf/*_same.yaml`, `results.txt`, and the
`exp_store/` outputs. Port anything still needed; nothing in the current tree references
`param_load_file`, so this tree is self-consistent without it.

Runs launched from `projects-v2/run_scripts` **before 2026-08-11** executed the archived
BenchMARL, including its `share_policy_params: False` default in `base_experiment.yaml`.
Check which sharing setting those runs actually used before comparing them to new results.

## Repo map

```
BenchMARL/                          training framework (experiment loop, algorithms, models)
rl/                                 torchrl fork (losses, collectors, MultiAgentMLP)
tensordict/                         tensordict fork (TensorDictParams)
VectorizedMultiAgentSimulator/      VMAS environments
ControllingBehavioralDiversity/     DiCo: het_control package, configs, run scripts
```

## Current work: shared-then-split policy parameters

**Goal.** The policy is an MLP. Early in training all agents share one set of parameters
and train jointly; at a switch point sharing stops and each agent trains its own copy.

**Approach chosen ("method 2", checkpoint branch).** Phase 1 runs with
`share_policy_params=True`; a script rewrites the checkpoint so agent network 0 is copied
into every agent slot; phase 2 restores it with `share_policy_params=False`. All agents
are identical at the instant of the switch, so behaviour is continuous and they diverge
from the first post-switch gradient. Critic, replay buffer, collector state, frame
counters, and (as of the `experiment.py:748` optimizer-state checkpointing added since
this section was written — see "Framework facts" below) optimizer state all carry over;
`split_checkpoint.py` expands the optimizer entries alongside the actor params so Adam's
per-parameter moments survive the shared→split rewrite too.

An in-process alternative ("method 1", gradient tying — run unshared from the start,
average gradients across agents until the switch) was designed and rejected in favour of
loud failures over silent ones.

**Note:** the `n_iters_param_save` / `param_load_file` mechanism already in
`~/projects/BenchMARL` is a lighter version of the same idea — it transfers only the
policy weights, so phase 2 restarts the critic, buffer and counters.

### Files added

```
ControllingBehavioralDiversity/het_control/
    run_scripts/run_split.py                    runner, stock Mlp policy, no callbacks
    run_scripts/split_checkpoint.py             the checkpoint rewrite
    conf/dispersion_maddpg_split_config.yaml    MADDPG / dispersion, 4 agents, switch 1_998_000
    conf/navigation_ippo_split_config.yaml      IPPO / navigation, 2 agents, switch 2_040_000
experiment-note.txt                             runbook: every command to run, in order
```

**Status (2026-08-13): dispersion/MADDPG switch-point sweep complete — all four arms run
to the full 10.2M-frame budget under one seed. See `experiment-note.txt` §12 for the run
details; §11 for why splitting itself (not restore mechanics or variance) causes the gain.**

- Smoke test (§2) passed. The flattened `TensorDictParams.state_dict()` key layout the
  regex assumes is **confirmed**: `actor_network_params.module.0.mlp.agent_networks.0.0.weight`
  in `loss_<group>`, `module.0.td_module.module.0.mlp.agent_networks.0.0.weight` in the
  collector. MADDPG here has **no** `target_actor_network_params` at all (`delay_actor` off,
  only the value net delayed), so 6 actor tensors per entry is the complete set.
- Design changed from one switch point to a **sweep at iterations 200/400/600/800**. The
  shared phase ran 0 → 4_800_000 frames (800 iters, 2:45 wall, return 0.08 → 0.773,
  checkpointing every 100 iters, optimizer state included) from
  `run_scripts/outputs/2026-08-11/15-17-59/maddpg_dispersion_mlp__dfc1e2e9_26_08_11-15_18_00`
  — this is the run that superseded the original 10-03-29 one named in earlier notes; that
  directory no longer exists in the tree.
- All four switch points were split (seed 726186) and run to 10_200_000 frames:
  `run_scripts/outputs/branches/maddpg_dispersion_split_{1200000,2400000,3600000,4800000}_seed726186/`.
  Final 200-episode eval means: @200 0.960, @400 0.970, @600 0.995, @800 0.996 — all well
  above the never-split restored baseline (0.860, `experiment-note.txt` §9). No paired
  no-split controls at 400/600/800, so this ranks switch points against each other and
  against that one baseline, not a full split-vs-no-split grid; single seed, so the
  200→800 gap is not yet separated from RNG-stream variance.
- Navigation/IPPO (§4) is deliberately untouched; dispersion is the only target for now.

Two traps found by running it, both now recorded in `experiment-note.txt` §6:
`max_n_frames` must be a multiple of `checkpoint_interval` or the final checkpoint is never
written (nothing validates this), and on restore BenchMARL writes checkpoints into the
**branch folder**, ignoring `hydra.run.dir` entirely.

The DiCo model and SND metric are **not** used in this experiment (plain MLP only), so
`SndCallback` / `ActionSpaceLoss` / `HetControlMlpEmpirical` are deliberately absent from
the new configs.

## Current work: DiCo baseline, desired_snd=6 (separate from the split-checkpoint work)

Unlike the split-checkpoint experiment above, this uses the actual DiCo model
(`HetControlMlpEmpirical` + `ActionSpaceLoss`) via `conf/dispersion_maddpg_config.yaml`
and `run_scripts/run_dispersion_maddpg.py`. `share_policy_params` does not apply to this
model (it hardcodes a shared trunk + unshared deviation net internally).

**Status (2026-08-18): killed at iteration 10/1667, not yet run to completion — see
`experiment-note.txt` §13.** Launch command is `$PY run_dispersion_maddpg.py
model.desired_snd=6` (seed=0, 10M frames, `checkpoint_interval=0` i.e. no checkpointing).
Needs ~7h10m wall time; killed deliberately when a 6h OnDemand session wasn't going to
cover it. Next step: relaunch the same command in an 8h+ session.

## Framework facts worth not re-deriving

- **`MultiAgentMLP` is a plain `nn.ModuleList`** of MLPs (`rl/torchrl/modules/models/multiagent.py:157`),
  one per agent, or a single one when `share_params=True`. No vmap, no functional params.
- **Parameter trees are frozen at loss construction.** `convert_to_functional` snapshots
  the module with `TensorDict.from_module(module, as_module=True)` and keeps a *meta
  deepcopy* of it (`rl/torchrl/objectives/common.py:229`, `:284`). The real parameters live
  in `loss.<name>_params` and are the *same objects* as the module's; buffers too, which is
  why DiCo can mutate `model.desired_snd[:]` in place and have it take effect
  (`het_control/callback.py:108`). Target params are **clones**, so in-place writes do not
  reach them. Parameters created after loss construction are invisible to the loss and to
  the optimizer, which BenchMARL builds once (`BenchMARL/benchmarl/experiment/experiment.py:429`).
- **Checkpoint contents** (`experiment.py:748-867`): `loss_<group>` (actor + critic params
  and both target sets), `collector` (incl. `policy_state_dict`), `buffer_<group>`,
  counters, and **`optimizers`** — per-parameter Adam state (`step`/`exp_avg`/`exp_avg_sq`),
  keyed by dotted parameter name rather than position so a layout-rewriting tool (e.g.
  `split_checkpoint.py`) can expand it consistently with the params it belongs to. Restoring
  a checkpoint without this key (pre-existing checkpoints) falls back to zero-initialized
  Adam moments with a warning, which Adam's bias correction turns into a large first-step
  burst that "shifts the whole curve" — measured up to +0.18 return on vmas/dispersion, per
  the code comment at `experiment.py:748`.
- **The collector's policy state is loaded with `strict=True`** (`rl/torchrl/collectors/collectors.py:969`),
  so any change to the policy's parameter structure must be mirrored there too.
- **On restore**, `folder_name = restore_file.parent.parent` and the experiment name comes
  from it (`experiment.py:491`); `save_folder` may not be set at the same time. Branches
  restoring from a shared folder overwrite each other's checkpoints — silently.
- **`validate()`** requires `evaluation_interval` and `checkpoint_interval` to be multiples
  of the per-iteration frame count (`experiment.py:263-280`): 6_000 off-policy, 60_000
  on-policy in the het_control experiment config.
- **`share_policy_params` reaches the policy model** identically in every algorithm
  (`ippo.py:144`, `mappo.py:148`, `maddpg.py:125`, `iddpg.py:125`, `isac.py:202`,
  `iql.py:108`, `qmix.py:114`, `vdn.py:112`). Critic sharing is a separate algorithm-level
  flag, `share_param_critic` (True for maddpg, False for ippo in het_control's configs).
- **`ModelConfig.get_model` passes `**asdict(self)`** (`BenchMARL/benchmarl/models/common.py:251`),
  so attributes set on a config instance that are not dataclass fields are silently ignored.
- `het_control/callback.py:17` `get_het_model` index-walks until it finds a
  `HetControlMlpEmpirical`; it does not terminate on a stock `Mlp` policy. Use
  `policy.modules()` with an `isinstance` check instead.

## Conventions

- Runs are launched from `het_control/run_scripts/`; hydra writes to `outputs/<date>/<time>/`
  there, and BenchMARL creates its own experiment folder inside that.
- `pkg://benchmarl/conf` is on the hydra searchpath in every config, so `model: layers/mlp`
  and the algorithm/experiment base configs resolve from the installed BenchMARL.
- Loggers default to wandb; disable with `experiment.loggers=[] experiment.create_json=False`
  for tests.
