from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any, NotRequired

import torch

from genesis_forge.genesis_env import GenesisEnv
from genesis_forge.managers.config import ConfigItem, ConfigItemDict, MdpFn
from genesis_forge.managers.config.mdp_fn import CurriculumMdpFn


class CurriculumConfig(ConfigItemDict):
    """Defines a curriculum item."""

    fn: Callable[..., None] | CurriculumMdpFn  # pyright: ignore[reportIncompatibleVariableOverride]
    """
    The curriculum function to execute, either a constructed `CurriculumMdpFn` or a plain
    function. Its arguments decide when it runs:

    - ``(env)`` runs at the start of each training iteration.
    - ``(env, envs_idx)`` runs when episodes end, for the environments in ``envs_idx``.
    """

    when: NotRequired[Callable[[GenesisEnv], bool | torch.Tensor] | MdpFn]
    """
    Only execute ``fn`` when this condition is true. It's a function of ``(env)`` that
    returns one bool, and it's checked each time ``fn`` is about to run.
    """

    cooldown_iterations: NotRequired[int]
    """
    After ``fn`` runs, wait this many iterations before checking ``when`` again. This is
    only for a function of ``(env)`` with a ``when``.
    """


class CurriculumConfigItem(ConfigItem):
    """A `CurriculumManager` item."""

    def __init__(self, name: str, cfg: CurriculumConfig, env: GenesisEnv):
        super().__init__(cfg, env)
        self.name = name
        self._when = cfg.get("when", None)
        self._cooldown = cfg.get("cooldown_iterations", 0)
        self._next_iteration = 0

        if inspect.isclass(self._when):
            raise TypeError(
                f"when={self._when.__name__} must be constructed, not passed as a class. "
                f"Use {self._when.__name__}(...)"
            )

        self.per_env = self.is_per_env(self._fn)

        if self._cooldown:
            if self.per_env:
                raise ValueError(
                    f"Curriculum item '{name}' runs when episodes end, so "
                    "'cooldown_iterations' doesn't apply to it."
                )
            if self._when is None:
                raise ValueError(
                    f"Curriculum item '{name}' needs a 'when' condition. 'when' is "
                    "required when 'cooldown_iterations' is set."
                )

    @property
    def is_gated(self) -> bool:
        """Whether this item has a ``when`` condition."""
        return self._when is not None

    def build(self, **kwargs: Any):
        super().build(**kwargs)
        if isinstance(self._when, MdpFn):
            self._when.context(self._env)
            self._when.safe_build()

    def reset(self, envs_idx: torch.Tensor):
        """
        Run a function that takes ``envs_idx`` for the environments whose episodes just
        ended, then reset the function and its ``when`` for the new episodes.
        """
        # Before the first step, no episode has been played yet
        if self.per_env and self._env.step_count > 0 and self._when_allows():
            self.execute(envs_idx=envs_idx)

        super().reset(envs_idx)
        if self._built and isinstance(self._when, MdpFn):
            self._when.reset(envs_idx)

    def on_iteration(self, iteration: int):
        """Run the function at the start of a training iteration, if its ``when`` allows."""
        if iteration < self._next_iteration or not self._when_allows():
            return
        self.execute()
        if self._cooldown:
            self._next_iteration = iteration + self._cooldown

    def logging_values(self) -> dict[str, float | torch.Tensor]:
        """The values the item's function reports for logging, if any."""
        if isinstance(self._fn, CurriculumMdpFn):
            return self._fn.logging_values()
        return {}

    def state_dict(self) -> dict[str, Any]:
        """What the item's function needs to resume training, if anything."""
        if isinstance(self._fn, CurriculumMdpFn):
            return self._fn.state_dict()
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Give the item's function what `state_dict()` returned."""
        if isinstance(self._fn, CurriculumMdpFn):
            self._fn.load_state_dict(state)

    def _when_allows(self) -> bool:
        """Whether the ``when`` condition is true, or there isn't one."""
        if self._when is None:
            return True
        result = self._when(self._env)
        if isinstance(result, torch.Tensor) and result.numel() != 1:
            raise TypeError(
                f"The 'when' condition of curriculum item '{self.name}' must return one "
                f"bool, got a tensor of shape {tuple(result.shape)}"
            )
        return bool(result)

    @staticmethod
    def is_per_env(fn: Any) -> bool:
        """
        Whether a curriculum function or condition takes ``envs_idx``, to act on each
        environment separately.
        """
        try:
            return "envs_idx" in inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False
