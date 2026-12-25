"""Looks up rewards for the curriculum functions and conditions."""

from __future__ import annotations

from typing import TYPE_CHECKING

from genesis_forge.genesis_env import GenesisEnv
from genesis_forge.managers.config import RewardConfigItem

if TYPE_CHECKING:
    from genesis_forge.managers.reward_manager import RewardManager


def get_reward_manager(env: GenesisEnv) -> RewardManager:
    """The environment's reward manager, or an error saying one is needed."""
    reward_manager = getattr(env, "managers", {}).get("reward")
    if reward_manager is None:
        raise RuntimeError("This curriculum function needs a RewardManager")
    return reward_manager


def get_reward_item(env: GenesisEnv, name: str) -> RewardConfigItem:
    """A reward's config item, by name."""
    reward_manager = get_reward_manager(env)
    if name not in reward_manager:
        raise KeyError(
            f"There's no reward named '{name}'. The rewards are {list(reward_manager)!r}"
        )
    return reward_manager[name]
