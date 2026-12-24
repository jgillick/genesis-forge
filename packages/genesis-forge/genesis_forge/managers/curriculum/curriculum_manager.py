from __future__ import annotations

import warnings
from collections.abc import Iterator

import torch

from genesis_forge.genesis_env import GenesisEnv
from genesis_forge.managers.base import BaseManager

from .config import CurriculumConfig, CurriculumConfigItem


class CurriculumManager(BaseManager):
    """
    Changes the environment as training progresses, like reward weights, function params,
    command ranges and terrain levels.

    Each item is a change, and when to make it. Most changes are global, and are made for
    every environment at once, at the start of a training iteration (see
    `GenesisEnv.iteration`). Per-env changes, like a terrain level, are made for each
    environment when its episode ends, before anything clears that episode's data.

    A ``when`` condition makes an item wait until the robot is doing well enough. A global
    condition turns the whole item on or off. A per-env condition picks which environments
    a per-env item changes. A global item can't have a per-env condition, since it gives a
    different answer for each environment, so the manager raises an error when it's
    created.

    The functions in `genesis_forge.mdp.curriculum` cover the common cases. Pass one
    ``iterations`` to set a value at fixed training iterations, or ``increment`` to add to
    it each time the item runs.

    Only the training script knows when an iteration starts, so pass
    ``steps_per_iteration`` when you create the environment (or set
    ``env.steps_per_iteration`` before training). Without it, every step counts as an
    iteration, and every stage comes far too early.

    Set ``enabled`` to False to stop all changes, like when you evaluate a policy.

    Args:
        env: The environment.
        cfg: The curriculum items.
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
                                iterations={0: -0.1, 500: -0.4, 1500: -1.0},
                            ),
                        },
                        # Widen the forward velocity commands
                        "velocity": {
                            "fn": curriculum.command_range(
                                command=self.velocity_command,
                                iterations={
                                    0: {"lin_vel_x": (-0.2, 0.2)},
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
        logging_enabled: bool = True,
        logging_tag: str = "Curriculum",
    ):
        super().__init__(env, type="curriculum")
        self.logging_enabled = logging_enabled
        self.logging_tag = logging_tag

        self.cfg: dict[str, CurriculumConfigItem] = {
            name: CurriculumConfigItem(name, item, env) for name, item in cfg.items()
        }
        self._global = [item for item in self.cfg.values() if not item.per_env]
        self._per_env = [item for item in self.cfg.values() if item.per_env]

        self._last_iteration: int | None = None
        self._clock_checked = False

    """
    Lifecycle Operations
    """

    def build(self):
        """
        Build the items, and put the global changes for the first iteration in place, so
        they hold from the first step.
        """
        for item in self.cfg.values():
            item.build()

        self._last_iteration = self.env.iteration
        if self.enabled:
            for item in self._global:
                if not item.is_gated:
                    item.step(self._last_iteration)

    def step(self):
        """
        At the start of each training iteration, make the global changes, and check the
        global conditions of the per-env items.
        """
        if not self.enabled:
            return
        iteration = self.env.iteration
        if iteration == self._last_iteration:
            return
        self._last_iteration = iteration
        self._check_clock()
        for item in self.cfg.values():
            item.step(iteration)

    def end_episodes(self, envs_idx: torch.Tensor | None = None):
        """
        Make the per-env changes for the environments whose episodes just ended, and log
        the values the curriculum has set.

        Runs before the other managers reset, while those episodes' rewards, terminations
        and final positions can still be read.
        """
        if envs_idx is None:
            envs_idx = self.env.all_envs_idx
        # Nothing has been played before the first step, so there's nothing to grade
        if not self.enabled or self.env.step_count == 0 or envs_idx.numel() == 0:
            return

        for item in self._per_env:
            item.run_for_envs(envs_idx)

        if self.logging_enabled:
            logging_dict = self.env.extras[self.env.extras_logging_key]
            for name, item in self.cfg.items():
                for key, value in item.logging_values().items():
                    logging_dict[f"{self.logging_tag} / {name} / {key}"] = value

    def reset(self, envs_idx: torch.Tensor | None = None):
        """
        Reset the curriculum functions for the new episodes.

        Runs after the reset events have placed the robots, so a function can record where
        each episode starts, like `curriculum.distance_at_least` does.
        """
        if envs_idx is None:
            envs_idx = self.env.all_envs_idx
        for item in self.cfg.values():
            item.reset(envs_idx)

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

    def _check_clock(self):
        """
        Warn, once, when the iteration clock is counting steps, since every stage would
        then arrive far too early. Per-env items that only run as episodes end don't read
        the clock, so they don't need it set.
        """
        if self._clock_checked:
            return
        self._clock_checked = True
        reads_clock = any(item.reads_clock for item in self.cfg.values())
        if reads_clock and self.env.steps_per_iteration is None:
            warnings.warn(
                "env.steps_per_iteration isn't set, so env.iteration is counting steps and "
                "the curriculum will reach each stage far too early. Pass it from your "
                "training config when you create the environment, for example "
                'MyEnv(steps_per_iteration=cfg["num_steps_per_env"]) for RSL-RL.',
                stacklevel=2,
            )
