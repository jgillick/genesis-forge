"""Curriculum functions that change a value, like a reward's weight or a command range."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from genesis_forge.genesis_env import GenesisEnv
from genesis_forge.managers.config import CurriculumMdpFn, MdpFn
from genesis_forge.managers.config.config_item import directional_clamp

from .helpers import get_reward_item

if TYPE_CHECKING:
    from genesis_forge.managers.command.command_manager import (
        CommandManager,
        CommandRangeValue,
    )


@dataclass(kw_only=True, eq=False)
class ValueCurriculumMdpFn(CurriculumMdpFn):
    """
    Base class for a curriculum function that changes a value, like `reward_weight`.

    It gives your function the ``iterations``, ``increment`` and ``limit`` params. Pass the
    current value to ``get_next_value()``, and set the value it returns. The value can be a
    number, a ``(min, max)`` range, or a dict of either.

    Example - Change the episode length::

        @dataclass(kw_only=True, eq=False)
        class episode_length(ValueCurriculumMdpFn):
            def __call__(self, env):
                length = self.get_next_value(env.max_episode_length_sec)
                env.set_max_episode_length(length)

    To keep the value when training resumes from a checkpoint, also give it ``get_value()``
    and ``set_value()``.

    Then use it like the built-in functions::

        "episode_length": {
            "fn": episode_length(iterations={500: 15, 1000: 20}),
        },
    """

    iterations: dict[int, Any] | None = None
    """The values to set, keyed on the training iteration to set each one at."""

    increment: Any = None
    """The amount to add each time the item runs."""

    limit: Any = None
    """The value an increment stops at."""

    def build(self):
        name = type(self).__name__
        if (self.iterations is None) == (self.increment is None):
            raise ValueError(
                f"{name} needs either iterations, to set the value at fixed iterations, "
                "or increment, to add to it each time the item runs"
            )
        if self.limit is not None and self.increment is None:
            raise ValueError(f"{name}'s limit only applies to an increment")
        if self.iterations is not None:
            if not self.iterations:
                raise ValueError(f"{name} needs at least one value in iterations")
            for key in self.iterations:
                if not isinstance(key, int) or key < 0:
                    raise ValueError(
                        f"{name}'s iterations are keyed on the training iteration, so each "
                        f"key must be an int of 0 or more, got {key!r}"
                    )

        # Which of the `iterations` was last applied. Cleared here so a param change sets
        # the value again.
        self._applied_iteration = None

    def get_value(self) -> Any:
        """
        Optional. The value now, which is saved in checkpoints. None, the default, saves
        nothing.
        """
        return None

    def set_value(self, value: Any) -> None:
        """Optional. Set the value that `get_value()` returned when a checkpoint was saved."""

    def state_dict(self) -> dict[str, Any]:
        value = self.get_value()
        if value is None:
            return {}
        return {"value": value, "applied_iteration": self._applied_iteration}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.set_value(state["value"])
        self._applied_iteration = state["applied_iteration"]

    def get_next_value(self, current: Any) -> Any:
        """
        The value to set now. Call it once each time your function runs.

        Args:
            current: The current value.

        Returns:
            The next value, or ``current`` itself when there's nothing to change.
        """
        if self.increment is not None:
            value = self._add(current, self.increment, self.limit)
            return current if value == current else value

        # Find the latest of the iterations that training has reached
        reached = [i for i in self.iterations if i <= self.env.iteration]
        if not reached:
            return current
        latest = max(reached)

        # Only set each value once, so anything else can still change it until the next one
        if latest == self._applied_iteration:
            return current
        self._applied_iteration = latest
        return self.iterations[latest]

    def _add(self, current: Any, increment: Any, limit: Any) -> Any:
        """Add to a number, a (min, max) range, or a dict of either, up to a limit."""
        # Named values: add to the ones in the increment
        if isinstance(current, Mapping):
            limits = limit or {}
            changed = {
                name: self._add(current[name], amount, limits.get(name))
                for name, amount in increment.items()
            }
            return {**current, **changed}

        # A single number
        if not isinstance(current, (tuple, list)):
            return directional_clamp(current + increment, increment, limit)

        # A range: turn the increment into a (min, max) pair. A single number widens the
        # range by that much at each end.
        if not isinstance(increment, (tuple, list)):
            increment = (-increment, increment)

        # Do the same for the limit
        if limit is None:
            limit = (None, None)
        elif not isinstance(limit, (tuple, list)):
            limit = (-limit, limit)

        # Add to each end of the range, stopping at its limit
        return type(current)(
            directional_clamp(value + step, step, end)
            for value, step, end in zip(current, increment, limit, strict=True)
        )


@dataclass(kw_only=True, eq=False)
class reward_weight(ValueCurriculumMdpFn):
    """
    Change a reward's weight.

    Pass ``iterations`` to set the weight at fixed training iterations, or ``increment``
    to add to it each time the item runs.

    Args:
        reward: The name of the reward in the `RewardManager`.
        iterations: The weights to set, keyed on the training iteration to set each one at.
        increment: The amount to add to the weight (+/-).
        limit: The weight an increment stops at, in whichever direction it is moving.

    Example - Change the weight at iterations 500 and 1500::

        "action_rate": {
            "fn": curriculum.reward_weight(
                reward="action_rate",
                iterations={500: -0.4, 1500: -1.0},
            ),
        },

    Example - Ramp in head pose tracking once the gait is good::

        "head_pose": {
            "when": curriculum.reward_at_least(reward="gait_phase", threshold=0.75),
            "fn": curriculum.reward_weight(
                reward="head_pose_tracking", increment=0.5, limit=4.0
            ),
            "cooldown_iterations": 5,
        },

    Tags: rewards, schedule
    """

    reward: str
    iterations: dict[int, float] | None = None
    increment: float | None = None
    limit: float | None = None

    def build(self):
        super().build()
        self._item = get_reward_item(self.env, self.reward)

    def __call__(self, env: GenesisEnv) -> None:
        self._item.weight = self.get_next_value(self._item.weight)

    def get_value(self) -> float:
        return self._item.weight

    def set_value(self, value: float) -> None:
        self._item.weight = value

    def logging_values(self) -> dict[str, float | torch.Tensor]:
        return {"weight": self._item.weight}


@dataclass(kw_only=True, eq=False)
class fn_param(ValueCurriculumMdpFn):
    """
    Change a param of an MDP function, like a reward's target height.

    Pass ``iterations`` to set the param at fixed training iterations, or ``increment`` to
    add to it each time the item runs. An increment works on a number or a ``(min, max)``
    range.

    The target is the function you configured, like the reward function you gave the
    `RewardManager`, so the change reaches the manager that uses it. Changing a param
    rebuilds the function.

    To change your own manager, give it a method of ``(env)`` and pass that as the item's
    ``fn`` instead.

    Args:
        target: The MDP function to change.
        param: The name of the param.
        iterations: The values to set, keyed on the training iteration to set each one at.
        increment: The amount to add (+/-). For a range, a single number moves the min
                   down and the max up by that much, and a ``(min, max)`` tuple adds each
                   to its own end.
        limit: The value an increment stops at, in whichever direction it is moving. For a
               range, a single number stops at ``(-limit, limit)``, or pass a
               ``(min, max)`` tuple.

    Example - Ask for longer steps at iteration 1000::

        "air_time": {
            "fn": curriculum.fn_param(
                target=air_time,  # <~ the function you gave the RewardManager
                param="time_threshold",
                iterations={1000: 0.5},
            ),
        },

    Example - Push harder while the robot stays upright::

        "push": {
            "when": curriculum.reward_at_least(reward="upright", threshold=0.8),
            "fn": curriculum.fn_param(
                target=push,  # <~ the function you gave the EventManager
                param="force",
                increment=(0.0, 5.0),  # <~ only raise the max
                limit=(10.0, 60.0),
            ),
            "cooldown_iterations": 10,
        },

    Tags: schedule
    """

    target: MdpFn
    param: str
    iterations: dict[int, Any] | None = None
    increment: float | tuple[float, float] | None = None
    limit: float | tuple[float, float] | None = None

    def build(self):
        super().build()
        if not isinstance(self.target, MdpFn):
            raise TypeError(
                f"The target must be an MDP function, not {type(self.target).__name__}. "
                "To change your own manager, give it a method of (env) and pass that as "
                "the item's fn."
            )
        # Setting a misspelled param would change nothing
        if self.param not in self.target._param_names():
            raise AttributeError(
                f"{type(self.target).__name__} has no param '{self.param}'. "
                f"Its params are {sorted(self.target._param_names())!r}"
            )
        current = getattr(self.target, self.param)
        if self.increment is not None and not (
            self._is_number(current) or self._is_range(current)
        ):
            raise TypeError(
                "An increment changes a number or a (min, max) range, and "
                f"{self.param} is {current!r}"
            )

    def __call__(self, env: GenesisEnv) -> None:
        current = getattr(self.target, self.param)
        value = self.get_next_value(current)
        # Setting a param rebuilds the function, so only set it when there's a change
        if value is not current:
            setattr(self.target, self.param, value)

    def get_value(self) -> Any:
        # A param can be anything, like an entity, and a checkpoint can't hold every kind
        current = getattr(self.target, self.param)
        is_saveable = self._is_number(current) or self._is_range(current)
        return current if is_saveable else None

    def set_value(self, value: Any) -> None:
        setattr(self.target, self.param, value)

    def logging_values(self) -> dict[str, float | torch.Tensor]:
        current = getattr(self.target, self.param)
        if self._is_range(current):
            return {f"{self.param} min": current[0], f"{self.param} max": current[1]}
        if self._is_number(current):
            return {self.param: current}
        return {}

    @staticmethod
    def _is_number(value: Any) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    @classmethod
    def _is_range(cls, value: Any) -> bool:
        return (
            isinstance(value, (tuple, list))
            and len(value) == 2
            and all(cls._is_number(end) for end in value)
        )


@dataclass(kw_only=True, eq=False)
class command_range(ValueCurriculumMdpFn):
    """
    Change a command manager's range.

    Pass ``iterations`` to set the range at fixed training iterations, or ``increment`` to
    widen it each time the item runs.

    For a range with named values, like ``lin_vel_x``, each range, increment and limit is a
    dict of those names. It only needs the ones it changes, and the others keep their
    current range.

    Args:
        command: The command manager.
        iterations: The ranges to set, keyed on the training iteration to set each one at.
        increment: How much to widen the range by. A single number moves the min down and
                   the max up by that much. A ``(min, max)`` tuple adds each to its own end.
        limit: The range an increment stops at. A single number stops at
               ``(-limit, limit)``, or pass a ``(min, max)`` tuple.

    Example - Set the range at iteration 1000::

        "velocity": {
            "fn": curriculum.command_range(
                command=self.velocity_command,
                iterations={
                    1000: {"lin_vel_x": (-0.4, 0.4), "ang_vel_z": (-1.0, 1.0)},
                },
            ),
        },

    Example - Raise the top speed while the robot follows its commands well::

        "top_speed": {
            "when": curriculum.reward_at_least(
                reward="command_linear_velocity", threshold=0.8
            ),
            "fn": curriculum.command_range(
                command=self.velocity_command,
                increment={"lin_vel_x": 0.1},
                limit={"lin_vel_x": 1.0},
            ),
            "cooldown_iterations": 5,
        },

    Tags: commands, schedule
    """

    command: CommandManager
    iterations: dict[int, CommandRangeValue | dict[str, CommandRangeValue]] | None = (
        None
    )
    increment: (
        float | tuple[float, float] | dict[str, float | tuple[float, float]] | None
    ) = None
    limit: (
        float | tuple[float, float] | dict[str, float | tuple[float, float]] | None
    ) = None

    def build(self):
        super().build()
        if self.iterations is not None:
            for value in self.iterations.values():
                self._check_names("range", value)
        if self.increment is not None:
            self._check_names("increment", self.increment)
        if self.limit is not None:
            self._check_names("limit", self.limit)
            if isinstance(self.limit, Mapping):
                unused = sorted(set(self.limit) - set(self.increment))
                if unused:
                    raise ValueError(
                        f"The limit has {unused!r}, which has no increment"
                    )

    def _check_names(self, kind: str, value: Any) -> None:
        """Make sure a value has the same shape as the command's range."""
        current = self.command.range
        if not isinstance(current, Mapping):
            if isinstance(value, Mapping):
                raise ValueError(
                    "The command range is a single (min, max), without named values, so "
                    f"each {kind} can't be a dict, got {value!r}"
                )
            return
        if not isinstance(value, Mapping):
            raise ValueError(
                f"The command range has named values {sorted(current)!r}, so each {kind} "
                f"must be a dict of them, got {value!r}"
            )
        unknown = sorted(set(value) - set(current))
        if unknown:
            raise ValueError(
                f"The command range has no {unknown!r}. "
                f"Its values are {sorted(current)!r}"
            )

    def __call__(self, env: GenesisEnv) -> None:
        current = self.command.range
        value = self.get_next_value(current)
        if value is current:
            return
        # Keep the current range of any names that aren't changing
        if isinstance(current, Mapping):
            value = {**current, **value}
        self.command.range = value

    def get_value(self) -> Any:
        return self.command.range

    def set_value(self, value: Any) -> None:
        self.command.range = value

    def logging_values(self) -> dict[str, float | torch.Tensor]:
        current = self.command.range
        if not isinstance(current, Mapping):
            return {"min": current[0], "max": current[1]}
        if self.iterations is None:
            names = set(self.increment)
        else:
            names = {name for value in self.iterations.values() for name in value}
        values = {}
        for name in names:
            values[f"{name} min"] = current[name][0]
            values[f"{name} max"] = current[name][1]
        return values
