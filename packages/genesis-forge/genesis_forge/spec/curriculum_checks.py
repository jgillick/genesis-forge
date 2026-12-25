"""Checks the curriculum items and functions in a spec, for :mod:`genesis_forge.spec.validation`."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

from genesis_forge.managers.config import CurriculumMdpFn
from genesis_forge.managers.curriculum.config import CurriculumConfigItem
from genesis_forge.mdp.curriculum import (
    RewardConditionMdpFn,
    ValueCurriculumMdpFn,
    command_range,
    fn_param,
    reward_weight,
    terrain_level,
)

from .refs import iter_refs, split_method, tag_of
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
        when = item.get("when")
        if when is None:
            yield "'cooldown_iterations' needs a 'when' condition"
        runs_per_env = self._runs_per_env(item.get("fn"))
        if runs_per_env:
            yield (
                "'cooldown_iterations' is only for a function that runs once per "
                "iteration, and this one runs when episodes end"
            )

    def startup_problems(self, fn: Any) -> Iterator[str]:
        """
        The problems with the function of an ``on_startup`` event. It runs before the curriculum
        is built, so it can't use a curriculum function's state, like the terrain level.
        """
        for target in iter_refs(fn):
            if not isinstance(target, str):
                continue
            name, method = split_method(target, self.functions)
            if method is None:
                continue
            info = self._info(self.functions[name])
            is_curriculum = info is not None and issubclass(info.cls, CurriculumMdpFn)
            if is_curriculum:
                yield (
                    f"'{target}' isn't ready when the 'on_startup' events run: move this "
                    "to 'on_reset'"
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
        changes_command = issubclass(info.cls, command_range)
        if changes_command:
            yield from self._command_problems(args)
        moves_levels = issubclass(info.cls, terrain_level)
        if moves_levels:
            yield from self._condition_problems(args)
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
        has_limit = args.get("limit") is not None
        if has_limit and not has_increment:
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
        ref = target["$ref"]
        target_fn = self.functions.get(ref) if isinstance(ref, str) else None
        target_info = self._info(target_fn)
        param = args.get("param")
        if target_info is None or param is None:
            return
        if not isinstance(param, str):
            yield f"this must be a param's name, got {param!r}", "param"
            return
        if param not in target_info.params:
            yield (
                f"'{target_info.name}' has no param '{param}', expected one of "
                f"{sorted(target_info.params)}",
                "param",
            )
            return
        has_increment = args.get("increment") is not None
        if has_increment:
            yield from self._increment_problems(param, target_fn, target_info)

    def _increment_problems(
        self, param: str, target_fn: dict[str, Any], target_info: FunctionInfo
    ) -> Iterator[tuple[str, str]]:
        """An increment needs a number or a (min, max) range to add to."""
        target_args = target_fn.get("args") or {}
        info = target_info.params[param]
        if not isinstance(target_args, dict):
            return
        is_set = param in target_args
        if not is_set and not info.has_default:
            return
        current = target_args[param] if is_set else info.default
        is_range = isinstance(current, list) and len(current) == 2
        ends = current if is_range else [current]
        can_add = all(self._is_number(end) for end in ends)
        if not can_add:
            yield (
                f"an increment needs a number or a (min, max) range, and '{param}' is "
                f"{current!r}",
                "increment",
            )

    def _command_problems(self, args: dict[str, Any]) -> Iterator[tuple[str, str]]:
        """Each value has to have the same names as the command's range, or none."""
        command = args.get("command")
        command_tag = tag_of(command)
        manager_id = command["$ref"] if command_tag == "$ref" else None
        command_range = None
        for manager in self.spec.managers:
            if manager.id == manager_id:
                command_range = manager.args.get("range")
        range_tag = tag_of(command_range)
        is_known = command_range is not None and range_tag is None
        if not is_known:
            return

        iterations = args.get("iterations")
        increment, limit = args.get("increment"), args.get("limit")
        values = [("increment", increment), ("limit", limit)]
        if isinstance(iterations, dict):
            values += [("iterations", value) for value in iterations.values()]
        for param, value in values:
            problem = self._name_problem(value, command_range)
            if problem is not None:
                yield problem, param
        if isinstance(increment, dict) and isinstance(limit, dict):
            unused = sorted(set(limit) - set(increment))
            if unused:
                yield f"the limit has {unused}, which has no increment", "limit"

    @staticmethod
    def _name_problem(value: Any, command_range: Any) -> str | None:
        """What's wrong with the names in a value for a command's range, or None."""
        if value is None:
            return None
        if not isinstance(command_range, dict):
            if isinstance(value, dict):
                return "the command has a single range, so this can't have names"
            return None
        names = sorted(command_range)
        if not isinstance(value, dict):
            return f"the command's range has names, so this needs them too: {names}"
        unknown = sorted(set(value) - set(command_range))
        if unknown:
            return f"the command's range has no {unknown}, expected some of {names}"
        return None

    def _condition_problems(self, args: dict[str, Any]) -> Iterator[tuple[str, str]]:
        """Each environment is promoted or demoted on its own."""
        for param in ("promote", "demote"):
            info = self._info(args.get(param))
            if info is None:
                continue
            is_per_env = CurriculumConfigItem.is_per_env(info.cls.__call__)
            if not is_per_env:
                yield (
                    f"'{info.name}' has to take 'envs_idx', and return True or False for "
                    "each of those environments",
                    param,
                )

    def _level_problems(self, args: dict[str, Any]) -> Iterator[tuple[str, str]]:
        terrain = self.spec.scene.terrain
        if terrain.type != "layout":
            yield "this needs a terrain made of subterrains", "terrain_manager"
            return
        ref = args.get("terrain_manager")
        ref_tag = tag_of(ref)
        manager_id = ref["$ref"] if ref_tag == "$ref" else None
        for manager in self.spec.managers:
            has_layout = manager.args.get("layout") is not None
            if manager.id == manager_id and not has_layout:
                yield (
                    f"set the 'layout' of '{manager_id}' to the terrain's layout, which "
                    "has the level of each subterrain",
                    "terrain_manager",
                )
        cell_levels = [cell.get("level", 0) for row in terrain.grid for cell in row]
        wrong_levels = [level for level in cell_levels if type(level) is not int]
        if wrong_levels:
            yield (
                f"every subterrain's 'level' must be a whole number, got {wrong_levels[0]!r}",
                "terrain_manager",
            )
            return
        levels = sorted(set(cell_levels))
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
        info = self._info(fn)
        if info is None:
            return False
        return CurriculumConfigItem.is_per_env(info.cls.__call__)

    def _info(self, fn: Any) -> FunctionInfo | None:
        """What the catalog has on a ``$fn`` value. None if it isn't one, or isn't known."""
        fn_tag = tag_of(fn)
        name = fn["$fn"] if fn_tag == "$fn" else None
        return self.registry.functions.get(name) if isinstance(name, str) else None

    @staticmethod
    def _is_number(value: Any) -> bool:
        # Python counts a bool as an int
        return isinstance(value, (int, float)) and not isinstance(value, bool)
