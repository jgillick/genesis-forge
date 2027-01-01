from __future__ import annotations

import warnings
from collections.abc import Iterator
from typing import Any

import torch

from genesis_forge.genesis_env import GenesisEnv
from genesis_forge.managers.base import BaseManager

from .config import CurriculumConfig, CurriculumConfigItem


class CurriculumManager(BaseManager):
    """
    Changes the environment as training progresses, like reward weights, function params,
    command ranges and terrain levels.

    Each item has a function to execute, and its arguments decide when it runs. A function
    of ``(env)`` runs at the start of each training iteration (see `GenesisEnv.iteration`).
    A function of ``(env, envs_idx)``, like a terrain level, runs for the environments
    whose episodes just ended, before anything clears those episodes' data.

    Add a ``when`` condition to make an item wait until the robot is doing well enough.
    See `CurriculumConfig` for the options.

    The functions in `genesis_forge.mdp.curriculum` cover the common cases. Pass one
    ``iterations`` to set a value at fixed training iterations, or ``increment`` to add to
    it each time the item runs.

    Only the training script knows when an iteration starts, so pass
    ``steps_per_iteration`` when you create the environment. Without it, every step counts
    as an iteration, and every change comes far too early.

    Args:
        env: The environment.
        cfg: The curriculum items.
        enabled: Whether to run the curriculum. Set it to False when you evaluate a policy.
        logging_enabled: Whether to log the values the curriculum sets.
        logging_tag: The section name the values are logged under.

    Example::

        class MyEnv(ManagedEnvironment):
            def config(self):
                ...
                self.curriculum_manager = CurriculumManager(
                    self,
                    cfg={
                        # Change the weight at iterations 500 and 1500
                        "action_rate": {
                            "fn": curriculum.reward_weight(
                                reward="action_rate",
                                iterations={500: -0.4, 1500: -1.0},
                            ),
                        },
                        # Widen the forward velocity commands
                        "velocity": {
                            "fn": curriculum.command_range(
                                command=self.velocity_command,
                                iterations={
                                    1000: {"lin_vel_x": (-0.4, 0.4)},
                                },
                            ),
                        },
                        # Ramp in a reward once another is good enough
                        "head_pose": {
                            "when": curriculum.reward_at_least(
                                reward="gait_phase", threshold=0.75
                            ),
                            "fn": curriculum.reward_weight(
                                reward="head_pose_tracking", increment=0.5, limit=4.0
                            ),
                            "cooldown_iterations": 5,
                        },
                    },
                )
    """

    def __init__(
        self,
        env: GenesisEnv,
        cfg: dict[str, CurriculumConfig],
        enabled: bool = True,
        logging_enabled: bool = True,
        logging_tag: str = "Curriculum",
    ):
        super().__init__(env, type="curriculum")
        self.enabled = enabled
        self.logging_enabled = logging_enabled
        self.logging_tag = logging_tag

        self.cfg: dict[str, CurriculumConfigItem] = {
            name: CurriculumConfigItem(name, item, env) for name, item in cfg.items()
        }
        self._iteration_items = [item for item in self.cfg.values() if not item.per_env]

        self._last_iteration: int | None = None
        self._steps_per_iteration_checked = False

    """
    Lifecycle Operations
    """

    def build(self):
        """
        Build the items, and run the ones for the first iteration, so their values are in
        place from the first step.
        """
        for item in self.cfg.values():
            item.build()

        self._last_iteration = self.env.iteration
        if self.enabled:
            for item in self._iteration_items:
                if not item.is_gated:
                    item.on_iteration(self._last_iteration)

    def step(self):
        """Run the per-iteration items when a new training iteration starts."""
        if not self.enabled:
            return
        iteration = self.env.iteration
        if iteration == self._last_iteration:
            return
        self._last_iteration = iteration
        self._check_steps_per_iteration()
        for item in self._iteration_items:
            item.on_iteration(iteration)

    def reset(self, envs_idx: torch.Tensor | None = None):
        """
        Run the items for the environments whose episodes just ended, and log the values
        the curriculum has set.

        Runs before the other managers reset, while those episodes' rewards, terminations
        and final positions can still be read.
        """
        if envs_idx is None:
            envs_idx = self.env.all_envs_idx
        if not self.enabled or envs_idx.numel() == 0:
            return

        for item in self.cfg.values():
            item.reset(envs_idx)

        if self.logging_enabled:
            logging_dict = self.env.extras[self.env.extras_logging_key]
            for name, item in self.cfg.items():
                for key, value in item.logging_values().items():
                    logging_dict[f"{self.logging_tag} / {name} / {key}"] = value

    def state_dict(self) -> dict[str, dict[str, Any]]:
        """
        How far each item has got, like the weights and terrain levels. Save it in your
        checkpoints, so the curriculum doesn't start over when you resume::

            runner.save(path, infos={"curriculum": env.curriculum_manager.state_dict()})
        """
        states = {name: item.state_dict() for name, item in self.cfg.items()}
        return {name: state for name, state in states.items() if state}

    def load_state_dict(self, state: dict[str, dict[str, Any]]) -> None:
        """
        Go back to what `state_dict()` returned. Call it once the environment is built, then
        reset the environment, so every episode starts with these values::

            infos = runner.load(checkpoint)
            env.iteration = runner.current_learning_iteration + 1
            env.curriculum_manager.load_state_dict(infos["curriculum"])
            env.reset()

        Items that aren't in ``state`` are left as they are.
        """
        for name, item_state in state.items():
            if name in self.cfg:
                self.cfg[name].load_state_dict(item_state)

    """
    Dict-like operations
    """

    def __getitem__(self, name: str) -> CurriculumConfigItem:
        """Get a curriculum item by name."""
        return self.cfg[name]

    def __contains__(self, name: str) -> bool:
        """Check if a curriculum item exists by name."""
        return name in self.cfg

    def __iter__(self) -> Iterator[str]:
        """Iterate over the curriculum item names."""
        return iter(self.cfg.keys())

    def __len__(self) -> int:
        """Get the number of curriculum items."""
        return len(self.cfg)

    """
    Internal methods
    """

    def _check_steps_per_iteration(self):
        """
        Warn, once, if an item runs each training iteration and
        `GenesisEnv.steps_per_iteration` isn't set, since every change would then come far
        too early.
        """
        if self._steps_per_iteration_checked:
            return
        self._steps_per_iteration_checked = True
        if self._iteration_items and self.env.steps_per_iteration is None:
            warnings.warn(
                "steps_per_iteration isn't set, so the curriculum counts every step as a "
                "training iteration. Set it when you create your environment: "
                'MyEnv(steps_per_iteration=cfg["num_steps_per_env"])',
                stacklevel=2,
            )
