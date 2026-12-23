#  Copyright (c) 2024.
#  ProrokLab (https://www.proroklab.org/)
#  All rights reserved.

"""Runner for the shared-then-split experiments.

Plain BenchMARL ``Mlp`` policy, no DiCo model and no extra callbacks.  Phase 1 and phase 2
are this same script with different overrides; ``split_checkpoint.py`` is the step in
between.  Pick the experiment with ``--config-name``:

    python run_split.py --config-name=dispersion_maddpg_split_config
    python run_split.py --config-name=navigation_ippo_split_config
"""

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from benchmarl.hydra_config import load_experiment_from_hydra


@hydra.main(
    version_base=None,
    config_path="../conf",
    config_name="dispersion_maddpg_split_config",
)
def hydra_experiment(cfg: DictConfig) -> None:
    hydra_choices = HydraConfig.get().runtime.choices
    task_name = hydra_choices.task

    print(f"\nAlgorithm: {hydra_choices.algorithm}, Task: {task_name}")
    print(f"share_policy_params: {cfg.experiment.share_policy_params}")
    print(f"restore_file: {cfg.experiment.restore_file}")
    print("\nLoaded config:\n")
    print(OmegaConf.to_yaml(cfg))

    experiment = load_experiment_from_hydra(cfg, task_name=task_name)
    experiment.run()


if __name__ == "__main__":
    hydra_experiment()
