from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any, NotRequired

import torch

from genesis_forge.genesis_env import GenesisEnv
from genesis_forge.managers.config import ConfigItem, ConfigItemDict, MdpFn
from genesis_forge.managers.config.mdp_fn import CurriculumMdpFn

Condition = Callable[..., bool | torch.Tensor] | MdpFn
"""
A ``when`` condition. A global condition is a function of ``(env)`` that returns one
bool. A per-env condition is a function of ``(env, envs_idx)`` that returns a bool tensor
of shape ``(len(envs_idx),)``.
"""


class CurriculumConfig(ConfigItemDict):
    """Defines a curriculum item."""

    fn: Callable[..., None] | CurriculumMdpFn  # pyright: ignore[reportIncompatibleVariableOverride]
    """
    The change to make, either a constructed `CurriculumMdpFn` or `PerEnvCurriculumMdpFn`,
    or a plain function. A plain function of ``(env)`` is global, and runs at the start of
    each training iteration. A function with an ``envs_idx`` argument is per-env, and runs
    for the environments whose episodes just ended.
    """

    when: NotRequired[Condition]
    """
    Only make the change when this is true. A global condition turns the whole item on or
    off. A per-env condition picks which environments a per-env item changes. It can't be
    used on a global item, since it gives a different answer for each environment.
    """

    cooldown_iterations: NotRequired[int]
    """
    After ``when`` lets the item run, wait this many iterations before checking it again.
    For an iteration or two after a change, the reward means still come mostly from
    episodes that started before it, so this gives the change time to show up. This is
    only for global items with a ``when``.
    """


def is_per_env(fn: Any) -> bool:
    """
    Whether a curriculum function or condition acts on each environment separately.

    Read from its ``per_env`` attribute, or else from its signature: a function with an
    ``envs_idx`` argument is per-env.
    """
    per_env = getattr(fn, "per_env", None)
    if isinstance(per_env, bool):
        return per_env
    try:
        return "envs_idx" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


class CurriculumConfigItem(ConfigItem):
    """
    A config item for the `CurriculumManager`, which decides when its function runs.
    """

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

        self.per_env = is_per_env(self._fn)
        self.per_env_when = self._when is not None and is_per_env(self._when)

        # Whether a global condition on a per-env item passed at its latest check. Closed
        # until the first check, at the start of the first iteration after the build.
        self._open = self._when is None or self.per_env_when

        if self.per_env_when and not self.per_env:
            raise ValueError(
                f"Curriculum item '{name}' is global, so its 'when' condition must be global "
                "too: a function of (env) that returns one bool. A per-env condition gives "
                "a different answer for each environment."
            )
        if self._cooldown:
            if self.per_env:
                raise ValueError(
                    f"Curriculum item '{name}' is per-env, which runs as episodes end, so "
                    "'cooldown_iterations' doesn't apply to it."
                )
            if self._when is None:
                raise ValueError(
                    f"Curriculum item '{name}' has 'cooldown_iterations' but no 'when' "
                    "condition. It runs every iteration without one."
                )

    @property
    def is_gated(self) -> bool:
        """Whether this item has a ``when`` condition."""
        return self._when is not None

    @property
    def reads_clock(self) -> bool:
        """
        Whether this item depends on the iteration clock: a global item, or a per-env item
        with a global condition, which is checked once per iteration.
        """
        return not self.per_env or (self._when is not None and not self.per_env_when)

    def build(self, **kwargs: Any):
        super().build(**kwargs)
        if isinstance(self._when, MdpFn):
            self._when.context(self._env)
            self._when.safe_build()

    def reset(self, envs_idx: torch.Tensor):
        super().reset(envs_idx)
        if self._built and isinstance(self._when, MdpFn):
            self._when.reset(envs_idx)

    def step(self, iteration: int):
        """
        Called at the start of each training iteration.

        Runs a global item, if its condition allows. For a per-env item, checks a global
        condition, which then holds until the next iteration.
        """
        if self.per_env:
            if self._when is not None and not self.per_env_when:
                self._open = self._global_when()
            return

        if iteration < self._next_iteration:
            return
        if self._when is not None and not self._global_when():
            return
        self.execute()
        if self._when is not None:
            self._next_iteration = iteration + self._cooldown

    def run_for_envs(self, envs_idx: torch.Tensor):
        """Run a per-env item for the environments whose episodes just ended."""
        if not self._open:
            return
        if self.per_env_when:
            active = self._when(self._env, envs_idx=envs_idx)
            if (
                not isinstance(active, torch.Tensor)
                or active.dtype != torch.bool
                or active.shape != envs_idx.shape
            ):
                raise TypeError(
                    f"The 'when' condition of curriculum item '{self.name}' must return a "
                    f"bool tensor of shape {tuple(envs_idx.shape)}, one value for each of "
                    f"envs_idx, got {_describe(active)}"
                )
            envs_idx = envs_idx[active]
        if envs_idx.numel() > 0:
            self.execute(envs_idx=envs_idx)

    def logging_values(self) -> dict[str, float | torch.Tensor]:
        """The values the item's function reports for logging, if any."""
        if isinstance(self._fn, CurriculumMdpFn):
            return self._fn.logging_values()
        return {}

    def _global_when(self) -> bool:
        """Evaluate a global ``when`` condition."""
        result = self._when(self._env)
        if isinstance(result, torch.Tensor):
            if result.numel() != 1:
                raise TypeError(
                    f"The 'when' condition of curriculum item '{self.name}' is global, so "
                    f"it must return one bool, got {_describe(result)}. A per-env "
                    "condition takes (env, envs_idx)."
                )
            return bool(result.item())
        return bool(result)


def _describe(value: Any) -> str:
    """A short description of a value's type and shape, for error messages."""
    if isinstance(value, torch.Tensor):
        return f"a {value.dtype} tensor of shape {tuple(value.shape)}"
    return type(value).__name__
