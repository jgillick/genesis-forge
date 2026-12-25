"""Checks the curriculum items and functions in a spec, for :mod:`genesis_forge.spec.validation`."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

from genesis_forge.managers.curriculum.config import CurriculumConfigItem
from genesis_forge.mdp.curriculum import (
    RewardConditionMdpFn,
    ValueCurriculumMdpFn,
    fn_param,
    reward_weight,
    terrain_level,
)

from .refs import tag_of
from .registry import FunctionInfo, Registry
from .schema import Spec


class CurriculumChecks:
    """
    Finds the mistakes in a spec's curriculum that would only show when the environment is
    built, like a reward that doesn't exist.

    Args:
        spec: The spec.
        registry: The catalog.
        functions: The function of each manager item, by its ``$ref`` name.
    """

    def __init__(
        self,
        spec: Spec,
        registry: Registry,
        functions: Mapping[str, dict[str, Any]],
    ):
        self.spec = spec
        self.registry = registry
        self.functions = functions

    def item_problems(self, item: dict[str, Any]) -> Iterator[str]:
        """The problems with an item's ``when`` and ``cooldown_iterations``."""
        has_cooldown = bool(item.get("cooldown_iterations"))
        if not has_cooldown:
            return
        if item.get("when") is None:
            yield "'cooldown_iterations' needs a 'when' condition"
        runs_per_env = self._runs_per_env(item.get("fn"))
        if runs_per_env:
            yield (
                "'cooldown_iterations' is only for a function that runs once per "
                "iteration, and this one runs when episodes end"
            )

    def function_problems(
        self, info: FunctionInfo, args: dict[str, Any]
    ) -> Iterator[tuple[str, str]]:
        """
        The problems with the arguments of a curriculum function or condition. Each is the
        problem, and the name of the argument it's about.
        """
        names_reward = issubclass(info.cls, (reward_weight, RewardConditionMdpFn))
        if names_reward:
            yield from self._reward_problems(args)
        changes_value = issubclass(info.cls, ValueCurriculumMdpFn)
        if changes_value:
            yield from self._value_problems(args)
        changes_param = issubclass(info.cls, fn_param)
        if changes_param:
            yield from self._target_problems(args)
        moves_levels = issubclass(info.cls, terrain_level)
        if moves_levels:
            yield from self._level_problems(args)

    def _reward_problems(self, args: dict[str, Any]) -> Iterator[tuple[str, str]]:
        reward = args.get("reward")
        rewards = self._reward_names()
        if reward is not None and reward not in rewards:
            yield f"there's no reward '{reward}', expected one of {rewards}", "reward"

    @staticmethod
    def _value_problems(args: dict[str, Any]) -> Iterator[tuple[str, str]]:
        iterations = args.get("iterations")
        has_iterations = iterations is not None
        has_increment = args.get("increment") is not None
        if has_iterations == has_increment:
            yield (
                "set either 'iterations', for the values to set at fixed iterations, or "
                "'increment', to add to the value each time the item runs",
                "iterations",
            )
        if iterations == {}:
            yield "add at least one iteration and its value", "iterations"
        if args.get("limit") is not None and not has_increment:
            yield "'limit' is only for an 'increment'", "limit"

    def _target_problems(self, args: dict[str, Any]) -> Iterator[tuple[str, str]]:
        target = args.get("target")
        if target is None:
            return
        target_tag = tag_of(target)
        if target_tag != "$ref":
            yield (
                "this has to be a '$ref' to one of the managers' functions, like "
                "'rewards.cfg.air_time'",
                "target",
            )
            return
        target_fn = self.functions.get(target["$ref"])
        target_info = (
            self.registry.functions.get(target_fn["$fn"]) if target_fn else None
        )
        param = args.get("param")
        if target_info is None or param is None or param in target_info.params:
            return
        yield (
            f"'{target_info.name}' has no param '{param}', expected one of "
            f"{sorted(target_info.params)}",
            "param",
        )

    def _level_problems(self, args: dict[str, Any]) -> Iterator[tuple[str, str]]:
        terrain = self.spec.scene.terrain
        if terrain.type != "layout":
            yield "this needs a terrain made of subterrains", "terrain_manager"
            return
        ref = args.get("terrain_manager")
        manager_id = ref["$ref"] if tag_of(ref) == "$ref" else None
        for manager in self.spec.managers:
            if manager.id == manager_id and manager.args.get("layout") is None:
                yield (
                    f"set the 'layout' of '{manager_id}' to the terrain's layout, which "
                    "has the level of each subterrain",
                    "terrain_manager",
                )
        levels = sorted({cell.get("level", 0) for row in terrain.grid for cell in row})
        if len(levels) < 2:
            yield (
                "every subterrain has the same 'level', so there's nothing to move "
                "between. Set the level of each one in the terrain",
                "terrain_manager",
            )
        start_level = args.get("start_level")
        if start_level is not None and start_level not in levels:
            yield (
                f"no subterrain has level {start_level}, expected one of {levels}",
                "start_level",
            )

    def _reward_names(self) -> list[str]:
        names = []
        for manager in self.spec.managers:
            info = self.registry.managers.get(manager.cls)
            rewards = manager.args.get("cfg")
            is_reward_manager = info is not None and info.type == "reward"
            if is_reward_manager and isinstance(rewards, dict):
                names += rewards
        return names

    def _runs_per_env(self, fn: Any) -> bool:
        """Whether a curriculum function runs when episodes end. False if it isn't known."""
        fn_tag = tag_of(fn)
        info = self.registry.functions.get(fn["$fn"]) if fn_tag == "$fn" else None
        if info is None:
            return False
        return CurriculumConfigItem.is_per_env(info.cls.__call__)
