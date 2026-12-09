from __future__ import annotations

import copy
from collections.abc import Callable

import genesis as gs
import torch
from rsl_rl.runners import OnPolicyRunner

from genesis_forge.training.experiment import Experiment
from genesis_forge.wrappers.rsl_rl import RslRlWrapper


def load_rsl_rl_policy(
    env: RslRlWrapper, exp: Experiment
) -> Callable[..., torch.Tensor]:
    """
    Load an experiment's policy, trained with RSL-RL's ``OnPolicyRunner``.

    ```python
    exp = Experiment.load("go2-basic")
    env = RslRlWrapper(Go2BasicEnv(num_envs=1, headless=False))
    env.build()

    policy = load_rsl_rl_policy(env, exp)
    run_policy(env, policy)
    ```

    Args:
        env: The environment, built and wrapped with the `RslRlWrapper`.
        exp: The experiment, from `Experiment.load()`.

    Returns:
        The inference policy, which returns the actions for the observations it's given.
    """
    runner = OnPolicyRunner(
        env, copy.deepcopy(exp.cfg), str(exp.log_dir), device=gs.device
    )
    runner.load(str(exp.checkpoint))
    return runner.get_inference_policy(device=gs.device)
