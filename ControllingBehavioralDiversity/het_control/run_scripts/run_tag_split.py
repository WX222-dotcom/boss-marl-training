"""simple_tag runner for FuPS / NoPS (stock Mlp, share_policy_params fixed for the whole run)
with the optional prey freeze. run_split.py stays callback-free for the other tasks.

    python run_tag_split.py --config-name=simple_tag_ippo_split_config \
        experiment.share_policy_params=True  simple_tag_freeze_policy_after_frames=3_000_000 seed=S   # FuPS
    python run_tag_split.py ... experiment.share_policy_params=False ...                               # NoPS

simple_tag_freeze_policy_after_frames=null (default) -> full self-play, as before.
"""

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from benchmarl.experiment import Experiment
from benchmarl.hydra_config import (
    load_algorithm_config_from_hydra,
    load_experiment_config_from_hydra,
    load_model_config_from_hydra,
    load_task_config_from_hydra,
)
from het_control.callback import FixedPrey, PreyFreeze


@hydra.main(version_base=None, config_path="../conf", config_name="simple_tag_ippo_split_config")
def main(cfg: DictConfig) -> None:
    task_name = HydraConfig.get().runtime.choices.task
    assert task_name == "vmas/simple_tag", task_name
    freeze_after = cfg.get("simple_tag_freeze_policy_after_frames")
    print(f"share_policy_params: {cfg.experiment.share_policy_params}, prey freeze after: {freeze_after}")
    prey_ckpt = cfg.get("simple_tag_prey_ckpt")
    if prey_ckpt is not None and freeze_after is not None:
        raise ValueError("simple_tag_prey_ckpt (fixed prey from frame 0) and "
                         "simple_tag_freeze_policy_after_frames are mutually exclusive")
    callbacks = []
    if prey_ckpt is not None:
        callbacks.append(FixedPrey(prey_ckpt))
    elif freeze_after is not None:
        callbacks.append(PreyFreeze(freeze_after))
    print(OmegaConf.to_yaml(cfg))
    experiment = Experiment(
        task=load_task_config_from_hydra(cfg.task, task_name),
        algorithm_config=load_algorithm_config_from_hydra(cfg.algorithm),
        model_config=load_model_config_from_hydra(cfg.model),
        critic_model_config=load_model_config_from_hydra(cfg.critic_model),
        seed=cfg.seed,
        config=load_experiment_config_from_hydra(cfg.experiment),
        callbacks=callbacks,
    )
    experiment.run()


if __name__ == "__main__":
    main()
