"""Conditions that decide when a curriculum function runs."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from genesis_forge.genesis_env import GenesisEnv
from genesis_forge.managers.config import MdpFn

from .helpers import get_reward_item, get_reward_manager


@dataclass(kw_only=True, eq=False)
class RewardConditionMdpFn(MdpFn):
    """
    Base class for a condition on a reward's mean per second, like `reward_at_least`.

    Your condition compares ``get_mean()`` with the threshold. Take an optional ``envs_idx``
    and pass it on, so the condition also works as `terrain_level`'s ``promote`` or
    ``demote``.

    Example - True when a penalty is close to zero::

        @dataclass(kw_only=True, eq=False)
        class reward_near_zero(RewardConditionMdpFn):
            def __call__(self, env, envs_idx=None):
                return abs(self.get_mean(envs_idx)) <= self.threshold
    """

    reward: str
    """The name of the reward in the `RewardManager`."""

    threshold: float
    """The mean reward per second to compare with."""

    before_weight: bool = True
    """
    Compare the reward before its weight is applied, so the threshold still means the
    same thing when a curriculum changes the weight.
    """

    def build(self):
        self._reward_manager = get_reward_manager(self.env)
        get_reward_item(self.env, self.reward)

    def get_mean(self, envs_idx: torch.Tensor | None = None) -> float | torch.Tensor:
        """
        The reward's mean per second, over the episodes that ended most recently.

        Args:
            envs_idx: Get the mean of each of these environments' own episode instead.

        Returns:
            The mean, or NaN before the first episode ends. With ``envs_idx``, a tensor of
            shape (len(envs_idx),).
        """
        if envs_idx is not None:
            return self._reward_manager.episode_mean_reward_for_envs(
                self.reward, envs_idx, before_weight=self.before_weight
            )
        # Comparing anything with NaN is false, so a condition waits for a real score
        if not self._reward_manager.has_last_episode_mean(self.reward):
            return math.nan
        return self._reward_manager.last_episode_mean_reward(
            self.reward, before_weight=self.before_weight
        )


@dataclass(kw_only=True, eq=False)
class reward_at_least(RewardConditionMdpFn):
    """
    A condition that's true when a reward's mean per second is at least a threshold.

    What it checks depends on where you use it:

    - As an item's ``when``: the average of the episodes that ended most recently. It's
      never true before the first episode ends.
    - As `terrain_level`'s ``promote`` or ``demote``: each environment's own episode.

    You can watch a reward before you use it, by giving it a weight of 0. If the reward has
    its own ``when``, only the time it was active counts toward the mean.

    Args:
        reward: The name of the reward in the `RewardManager`.
        threshold: The mean reward per second it must reach.
        before_weight: Compare the reward before its weight is applied.

    Tags: rewards
    """

    def __call__(
        self, env: GenesisEnv, envs_idx: torch.Tensor | None = None
    ) -> bool | torch.Tensor:
        return self.get_mean(envs_idx) >= self.threshold


@dataclass(kw_only=True, eq=False)
class reward_below(RewardConditionMdpFn):
    """
    A condition that's true when a reward's mean per second is below a threshold.

    It reads the reward the same way as `reward_at_least`.

    Args:
        reward: The name of the reward in the `RewardManager`.
        threshold: The mean reward per second it must stay under.
        before_weight: Compare the reward before its weight is applied.

    Tags: rewards
    """

    def __call__(
        self, env: GenesisEnv, envs_idx: torch.Tensor | None = None
    ) -> bool | torch.Tensor:
        return self.get_mean(envs_idx) < self.threshold
