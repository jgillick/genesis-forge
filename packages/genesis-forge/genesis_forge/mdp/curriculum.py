"""
Curriculum functions, for the `CurriculumManager`. These are the changes it makes as
training progresses, and the conditions that decide when to make them.

A curriculum changes the settings the other managers already use, like a reward's
weight, a param of an MDP function, or a command range. The managers read these settings
on every step, so a change takes effect on the next one. Changing a param of an MDP
function rebuilds the function, the same as changing it anywhere else.

Pass a change ``iterations`` to set the value at fixed training iterations (see
`GenesisEnv.iteration`). Each stage's value holds until the next stage starts. If there's
no stage at 0, the value stays as you configured it until the first stage. Or pass
``increment``, and an optional ``limit``, to add to the value each time the item runs.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import genesis as gs
import torch

from genesis_forge.genesis_env import GenesisEnv
from genesis_forge.managers.config import (
    CurriculumMdpFn,
    MdpFn,
    PerEnvCurriculumMdpFn,
    RewardConfigItem,
)
from genesis_forge.managers.config.config_item import directional_clamp
from genesis_forge.managers.curriculum.config import is_per_env

if TYPE_CHECKING:
    from genesis.engine.entities import RigidEntity

    from genesis_forge.managers.command.command_manager import (
        CommandManager,
        CommandRangeValue,
    )
    from genesis_forge.managers.reward_manager import RewardManager
    from genesis_forge.managers.terrain_manager import TerrainManager


def current_stage(iterations: Mapping[int, Any], iteration: int) -> int | None:
    """
    Find the stage in effect at an iteration, which is the last stage to have started.

    Args:
        iterations: The stages, keyed on the iteration each one starts at.
        iteration: The training iteration.

    Returns:
        The key of the stage in effect, or None before the first stage.
    """
    started = [key for key in iterations if key <= iteration]
    return max(started) if started else None


"""
Changes
"""


@dataclass(kw_only=True, eq=False)
class _change(CurriculumMdpFn):
    """Sets a value at fixed iterations, or adds to it each time the item runs."""

    iterations: dict[int, Any] | None = None
    """The value for each stage, keyed on the iteration the stage starts at."""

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
        if self.iterations is None:
            return
        if self.limit is not None:
            raise ValueError(f"{name}'s limit only applies to an increment")
        if not self.iterations:
            raise ValueError(f"{name} needs at least one stage in iterations")
        for key in self.iterations:
            if not isinstance(key, int) or key < 0:
                raise ValueError(
                    f"{name}'s iterations are keyed on the training iteration each stage "
                    f"starts at, so each key must be an int of 0 or more, got {key!r}"
                )
        # Set the stage in effect again on the next call, since a param has changed
        self._applied = None

    def __call__(self, env: GenesisEnv) -> None:
        if self.iterations is None:
            current = self._get()
            value = self._add(current, self.increment, self.limit)
            # At the limit, leave it be, since setting an MDP function's param rebuilds it
            if value != current:
                self._set(value)
            return

        stage = current_stage(self.iterations, env.iteration)
        # Only set it when the stage changes, so anything else can still change the value
        # between stages
        if stage is None or stage == self._applied:
            return
        self._applied = stage
        self._set(self.iterations[stage])

    def _get(self) -> Any:
        """The current value."""
        raise NotImplementedError

    def _set(self, value: Any) -> None:
        """Change the value."""
        raise NotImplementedError

    def _add(self, current: Any, increment: Any, limit: Any) -> Any:
        """Add to a number, or to each end of a (min, max) range, up to a limit."""
        if not isinstance(current, (tuple, list)):
            return directional_clamp(current + increment, increment, limit)
        # A single number widens the range by that much at each end
        if not isinstance(increment, (tuple, list)):
            increment = (-increment, increment)
        if limit is None:
            limit = (None, None)
        elif not isinstance(limit, (tuple, list)):
            limit = (-limit, limit)
        return type(current)(
            directional_clamp(value + step, step, end)
            for value, step, end in zip(current, increment, limit, strict=True)
        )


@dataclass(kw_only=True, eq=False)
class reward_weight(_change):
    """
    Change a reward's weight.

    Pass ``iterations`` to set the weight at fixed training iterations, or ``increment``
    to add to it each time the item runs.

    Args:
        reward: The name of the reward in the `RewardManager`.
        iterations: The weight for each stage, keyed on the iteration the stage starts at.
        increment: The amount to add to the weight (+/-).
        limit: The weight an increment stops at, in whichever direction it is moving.

    Example - Change the weight at iterations 500 and 1500::

        "action_rate": {
            "fn": curriculum.reward_weight(
                reward="action_rate",
                iterations={0: -0.1, 500: -0.4, 1500: -1.0},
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
    """

    reward: str
    iterations: dict[int, float] | None = None
    increment: float | None = None
    limit: float | None = None

    def build(self):
        super().build()
        self._item = _reward_item(self.env, self.reward)

    def _get(self) -> float:
        return self._item.weight

    def _set(self, value: float) -> None:
        self._item.weight = value

    def logging_values(self) -> dict[str, float | torch.Tensor]:
        return {"weight": self._item.weight}


@dataclass(kw_only=True, eq=False)
class fn_param(_change):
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
        iterations: The value for each stage, keyed on the iteration the stage starts at.
        increment: The amount to add (+/-). For a range, a single number moves the min
                   down and the max up by that much, and a ``(min, max)`` tuple adds each
                   to its own end.
        limit: The value an increment stops at, in whichever direction it is moving. For a
               range, a single number stops at ``(-limit, limit)``, or pass a
               ``(min, max)`` tuple.

    Example - Ask for longer steps at iteration 1000::

        air_time = rewards.feet_air_time(
            contact_manager=self.foot_contact_manager,
            time_threshold=0.3,
        )
        self.reward_manager = RewardManager(
            self, cfg={"air_time": {"weight": 1.0, "fn": air_time}}
        )
        self.curriculum_manager = CurriculumManager(
            self,
            cfg={
                "air_time": {
                    "fn": curriculum.fn_param(
                        target=air_time,
                        param="time_threshold",
                        iterations={0: 0.3, 1000: 0.5},
                    ),
                },
            },
        )

    Example - Push harder while the robot stays upright::

        push = events.push_force(entity=self.robot, force=(10.0, 20.0))
        self.event_manager = EventManager(
            self,
            on_interval={
                "push": {
                    "fn": push,
                    "interval_range_s": (4.0, 8.0),
                    "duration_range_s": (0.1, 0.3),
                },
            },
        )
        self.curriculum_manager = CurriculumManager(
            self,
            cfg={
                "push": {
                    "when": curriculum.reward_at_least(reward="upright", threshold=0.8),
                    "fn": curriculum.fn_param(
                        target=push,
                        param="force",
                        increment=(0.0, 5.0),  # <~ only raise the max
                        limit=(10.0, 60.0),
                    ),
                    "cooldown_iterations": 10,
                },
            },
        )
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
        current = self._get()
        if self.increment is not None and not (
            self._is_number(current) or self._is_range(current)
        ):
            raise TypeError(
                "An increment changes a number or a (min, max) range, and "
                f"{self.param} is {current!r}"
            )

    def _get(self) -> Any:
        return getattr(self.target, self.param)

    def _set(self, value: Any) -> None:
        setattr(self.target, self.param, value)

    def logging_values(self) -> dict[str, float | torch.Tensor]:
        current = self._get()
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
class command_range(_change):
    """
    Change a command manager's range.

    Pass ``iterations`` to set the range at fixed training iterations, or ``increment`` to
    widen it each time the item runs.

    For a range with named values, like ``lin_vel_x``, each stage, increment and limit is a
    dict of those names. It only needs the ones it changes, and the others keep their
    current range.

    Args:
        command: The command manager.
        iterations: The range for each stage, keyed on the iteration the stage starts at.
        increment: How much to widen the range by. A single number moves the min down and
                   the max up by that much. A ``(min, max)`` tuple adds each to its own end.
        limit: The range an increment stops at. A single number stops at
               ``(-limit, limit)``, or pass a ``(min, max)`` tuple.

    Example - Set the range at iteration 1000::

        "velocity": {
            "fn": curriculum.command_range(
                command=self.velocity_command,
                iterations={
                    0: {"lin_vel_x": (-0.2, 0.2)},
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
            for stage in self.iterations.values():
                self._check_names("stage", stage)
            return
        self._check_names("increment", self.increment)
        if self.limit is None:
            return
        self._check_names("limit", self.limit)
        if isinstance(self.limit, Mapping):
            unused = sorted(set(self.limit) - set(self.increment))
            if unused:
                raise ValueError(f"The limit has {unused!r}, which has no increment")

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

    def _get(self) -> Any:
        return self.command.range

    def _set(self, value: Any) -> None:
        if isinstance(self.command.range, Mapping):
            value = {**self.command.range, **value}
        # The range setter checks the change against the command's shape
        self.command.range = value

    def _add(self, current: Any, increment: Any, limit: Any) -> Any:
        if not isinstance(current, Mapping):
            return super()._add(current, increment, limit)
        limit = limit or {}
        value = dict(current)
        for name, amount in increment.items():
            value[name] = super()._add(current[name], amount, limit.get(name))
        return value

    def logging_values(self) -> dict[str, float | torch.Tensor]:
        current = self.command.range
        if not isinstance(current, Mapping):
            return {"min": current[0], "max": current[1]}
        if self.iterations is None:
            names = set(self.increment)
        else:
            names = {name for stage in self.iterations.values() for name in stage}
        values = {}
        for name in names:
            values[f"{name} min"] = current[name][0]
            values[f"{name} max"] = current[name][1]
        return values


@dataclass(kw_only=True, eq=False)
class terrain_level(PerEnvCurriculumMdpFn):
    """
    Move each environment up or down a list of terrain levels when its episode ends,
    based on how well it did.

    The levels come from the ``level`` of each subterrain in your `TerrainLayout`, lowest
    first. Several subterrains can share a level, and an environment is placed on one of
    them at random each time it moves to that level. For a terrain that isn't from a
    layout, pass ``levels`` instead.

    Every environment starts on ``start_level``. An environment that does well enough
    moves up a level, and one that does badly moves down. If both are true, it moves
    down. An environment that moves past the top level starts again on a random level,
    so the policy keeps practicing the easier ones.

    Pass `subterrain` to `reset.subterrain_center`, so each environment is placed at the
    center of its level's subterrain::

        self.terrain_layout = terrain.TerrainLayout(
            scene,
            grid=[
                [terrain.Flat(level=0)],
                [terrain.RandomUniform(level=1, max_height=0.05)],
                [terrain.RandomUniform(level=2, max_height=0.1)],
            ],
        )
        ...
        self.terrain_curriculum = curriculum.terrain_level(
            terrain_manager=self.terrain_manager,
            promote=curriculum.reward_at_least(
                reward="command_linear_velocity", threshold=0.8, per_env=True
            ),
            demote=curriculum.reward_below(
                reward="command_linear_velocity", threshold=0.5, per_env=True
            ),
        )
        self.event_manager = EventManager(
            self,
            on_reset={
                "position": {
                    "fn": reset.subterrain_center(
                        terrain_manager=self.terrain_manager,
                        subterrain=self.terrain_curriculum.subterrain,
                        radius=0.5,
                    ),
                },
            },
        )
        ...
        self.curriculum_manager = CurriculumManager(
            self, cfg={"terrain": {"fn": self.terrain_curriculum}}
        )

    Args:
        terrain_manager: The terrain manager.
        levels: Instead of each subterrain's ``level``, the subterrains of each level,
                easiest first. A level can be a subterrain name, a type name shared by
                several subterrains, or a list of names. The levels are then numbered
                from 0, in this order.
        promote: A per-env condition, of ``(env, envs_idx)``, that is true where an
                 environment should move up.
        demote: A per-env condition, of ``(env, envs_idx)``, that is true where an
                environment should move down.
        demote_terminated: Move an environment down when its episode was terminated, like
                           when the robot falls, rather than timed out.
        start_level: The level every environment starts on. Defaults to the lowest.
    """

    terrain_manager: TerrainManager
    levels: list[str | list[str]] | None = None
    promote: Callable[..., torch.Tensor] | MdpFn | None = None
    demote: Callable[..., torch.Tensor] | MdpFn | None = None
    demote_terminated: bool = True
    start_level: int | None = None

    def build(self):
        if self.levels is None:
            numbers, options = self._levels_from_layout()
        else:
            if len(self.levels) == 0:
                raise ValueError("terrain_level needs at least one level")
            numbers = list(range(len(self.levels)))
            options = [self.terrain_manager.indices(level) for level in self.levels]
        num_levels = len(numbers)
        # Each environment's level is kept as its position in the sorted levels, and the
        # level numbers are only for showing
        self._numbers = torch.tensor(numbers, device=gs.device, dtype=torch.long)

        start = numbers[0] if self.start_level is None else self.start_level
        if start not in numbers:
            raise ValueError(
                f"start_level must be one of the levels {numbers}, got {self.start_level}"
            )
        start_rank = numbers.index(start)
        for name, condition in (("promote", self.promote), ("demote", self.demote)):
            if condition is None:
                continue
            if not is_per_env(condition):
                raise ValueError(
                    f"terrain_level's {name} condition must be per-env, a function of "
                    "(env, envs_idx), since each environment moves on its own"
                )
            if isinstance(condition, MdpFn):
                condition.context(self.env)
                condition.safe_build()

        # Each level's subterrain indices, padded to the most any level has
        width = max(len(o) for o in options)
        self._options = torch.stack(
            [torch.cat([o, o[:1].expand(width - len(o))]) for o in options]
        )
        self._num_options = torch.tensor(
            [len(o) for o in options], device=gs.device, dtype=torch.long
        )

        managers = getattr(self.env, "managers", {})
        self._termination_manager = managers.get("termination")

        # The levels survive a param change, so training carries on from where it got to
        num_envs = self.env.num_envs
        if getattr(self, "_level", None) is None:
            self._level = torch.full(
                (num_envs,), start_rank, device=gs.device, dtype=torch.long
            )
            self._max_level = self._level.clone()
        else:
            self._level.clamp_(max=num_levels - 1)
            self._max_level.clamp_(max=num_levels - 1)
        self._subterrain = self._sample_subterrains(self._level)

    @property
    def level(self) -> torch.Tensor:
        """The level number of each environment. Shape is (num_envs,)."""
        return self._numbers[self._level]

    def subterrain(self) -> torch.Tensor:
        """
        The subterrain index each environment is placed on, for its level. Shape is
        (num_envs,).

        Pass this method to `reset.subterrain_center`'s ``subterrain``, which
        calls it on every reset.
        """
        return self._subterrain

    def reset(self, envs_idx: torch.Tensor) -> None:
        # The conditions are only called from here, so they're reset from here too
        for condition in (self.promote, self.demote):
            if isinstance(condition, MdpFn):
                condition.reset(envs_idx)

    def __call__(self, env: GenesisEnv, envs_idx: torch.Tensor) -> None:
        num_levels = len(self._numbers)
        up = self._evaluate(self.promote, envs_idx)
        down = self._evaluate(self.demote, envs_idx)
        if self.demote_terminated and self._termination_manager is not None:
            down = down | self._termination_manager.terminated[envs_idx]
        up = up & ~down

        previous = self._level[envs_idx]
        level = previous + up.long() - down.long()

        # Track the highest level each environment has reached
        self._max_level[envs_idx] = torch.maximum(
            self._max_level[envs_idx], level.clamp(max=num_levels - 1)
        )

        # Past the top level, start again on a random level
        random_level = torch.randint_like(level, num_levels)
        level = torch.where(level >= num_levels, random_level, level.clamp(min=0))
        self._level[envs_idx] = level

        # Pick a subterrain for the environments that changed level
        self._subterrain[envs_idx] = torch.where(
            level != previous,
            self._sample_subterrains(level),
            self._subterrain[envs_idx],
        )

    def logging_values(self) -> dict[str, float | torch.Tensor]:
        return {
            "level_mean": self._numbers[self._level].float().mean(),
            "level_max": self._numbers[self._max_level].max().float(),
        }

    def _levels_from_layout(self) -> tuple[list[int], list[torch.Tensor]]:
        """The layout's level numbers, lowest first, and the subterrain indices of each."""
        levels = self.terrain_manager.subterrain_levels
        if levels is None:
            raise ValueError(
                "terrain_level reads each subterrain's level from its TerrainLayout, and "
                "this terrain isn't from one. Pass levels=[...] with the subterrain names "
                "of each level instead."
            )
        numbers = sorted(set(levels))
        if len(numbers) < 2:
            raise ValueError(
                f"Every subterrain is on level {numbers[0]}, so there's nothing to move "
                "between. Give each subterrain its level, like "
                "terrain.RandomUniform(level=1, ...), or pass levels=[...]."
            )
        options = [
            torch.tensor(
                [i for i, level in enumerate(levels) if level == number],
                device=gs.device,
                dtype=torch.long,
            )
            for number in numbers
        ]
        return numbers, options

    def _evaluate(
        self, condition: Callable[..., torch.Tensor] | MdpFn | None, envs_idx
    ) -> torch.Tensor:
        """A per-env condition's result, or all false when there's no condition."""
        if condition is None:
            return torch.zeros(envs_idx.shape, device=gs.device, dtype=torch.bool)
        result = condition(self.env, envs_idx=envs_idx)
        if (
            not isinstance(result, torch.Tensor)
            or result.dtype != torch.bool
            or result.shape != envs_idx.shape
        ):
            raise TypeError(
                "terrain_level's promote and demote conditions must return a bool tensor "
                f"with one value for each of envs_idx, shape {tuple(envs_idx.shape)}"
            )
        return result

    def _sample_subterrains(self, level: torch.Tensor) -> torch.Tensor:
        """A random subterrain index from each environment's level"""
        choice = (
            torch.rand(level.shape, device=gs.device) * self._num_options[level]
        ).long()
        return self._options[level, choice]


"""
Conditions
"""


@dataclass(kw_only=True, eq=False)
class _reward_condition(MdpFn):
    """Compares a reward's mean per second with a threshold."""

    reward: str
    """The name of the reward in the `RewardManager`."""

    threshold: float
    """The mean reward per second to compare with."""

    per_env: bool = False
    """
    Check each environment's episode that just ended, rather than the mean of the latest
    episodes to end. Use this for a per-env curriculum item.
    """

    before_weight: bool = True
    """
    Compare the reward before its weight is applied, so the threshold still means the
    same thing when a curriculum changes the weight.
    """

    def build(self):
        self._reward_manager = _reward_manager(self.env)
        _reward_item(self.env, self.reward)

    def __call__(
        self, env: GenesisEnv, envs_idx: torch.Tensor | None = None
    ) -> bool | torch.Tensor:
        if self.per_env:
            if envs_idx is None:
                raise ValueError(
                    f"{type(self).__name__}(per_env=True) grades the environments whose "
                    "episodes just ended, so it needs envs_idx"
                )
            mean = self._reward_manager.episode_mean_reward_for_envs(
                self.reward, envs_idx, before_weight=self.before_weight
            )
        else:
            mean = self._reward_manager.last_episode_mean_reward(
                self.reward, before_weight=self.before_weight
            )
        return self._passes(mean)

    def _passes(self, mean):
        raise NotImplementedError


@dataclass(kw_only=True, eq=False)
class reward_at_least(_reward_condition):
    """
    A condition that's true when a reward's mean per second is at least a threshold.

    By default, it reads `RewardManager.last_episode_mean_reward`, which is the mean over
    the latest episodes to end together. Early in training, only a few episodes end at
    once, so this value is noisy. With ``per_env=True``, it reads each environment's mean
    for the episode that just ended, from `RewardManager.episode_mean_reward_for_envs`.

    A reward with a weight of 0 still counts, so you can watch a reward before you ramp it
    in. For a reward with its own ``when``, the mean is per second the reward was active,
    not per second of the episode.

    Args:
        reward: The name of the reward in the `RewardManager`.
        threshold: The mean reward per second it must reach.
        per_env: Check each environment's episode that just ended. Use this for a per-env
                 item.
        before_weight: Compare the reward before its weight is applied.
    """

    def _passes(self, mean):
        return mean >= self.threshold


@dataclass(kw_only=True, eq=False)
class reward_below(_reward_condition):
    """
    A condition that's true when a reward's mean per second is below a threshold.

    It reads the reward the same way as `reward_at_least`.

    Args:
        reward: The name of the reward in the `RewardManager`.
        threshold: The mean reward per second it must stay under.
        per_env: Check each environment's episode that just ended. Use this for a per-env
                 item.
        before_weight: Compare the reward before its weight is applied.
    """

    def _passes(self, mean):
        return mean < self.threshold


@dataclass(kw_only=True, eq=False)
class _distance_condition(MdpFn):
    """Compares how far each environment's entity is from where its episode started."""

    distance: float
    """The distance, in meters, across the ground (x and y)."""

    entity: RigidEntity | None = None
    """The entity to measure. Defaults to ``env.robot``."""

    per_env: ClassVar[bool] = True

    def build(self):
        entity = self.resolve_entity(self.entity)
        # Keep the start positions through a param change, since the episodes carry on
        if getattr(self, "_entity", None) is not entity:
            self._entity = entity
            self._start = entity.get_pos()[:, :2].clone()

    def reset(self, envs_idx: torch.Tensor) -> None:
        # The curriculum resets after the reset events, so the entity is already where its
        # new episode starts
        self._start[envs_idx] = self._entity.get_pos()[envs_idx, :2]

    def __call__(self, env: GenesisEnv, envs_idx: torch.Tensor) -> torch.Tensor:
        moved = self._entity.get_pos()[envs_idx, :2] - self._start[envs_idx]
        return self._passes(torch.linalg.norm(moved, dim=-1))

    def _passes(self, moved: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


@dataclass(kw_only=True, eq=False)
class distance_at_least(_distance_condition):
    """
    A per-env condition that's true where the robot got at least this far from where its
    episode started.

    It measures the distance across the ground, in x and y, from where the robot was
    placed to where it is when its episode ends. The start is recorded after your reset
    events place the robot, so it works with any placement function.

    On a terrain curriculum, a robot that gets far enough to reach the edge of its
    subterrain has learned to cross that ground, whichever way it walked. For a
    subterrain 12m across with the robot starting in the middle, that's 6m.

    Args:
        distance: How far the robot must get, in meters.
        entity: The entity to measure. Defaults to ``env.robot``.
    """

    def _passes(self, moved: torch.Tensor) -> torch.Tensor:
        return moved >= self.distance


@dataclass(kw_only=True, eq=False)
class distance_below(_distance_condition):
    """
    A per-env condition that's true where the robot ended its episode closer than this to
    where it started.

    It measures the distance the same way as `distance_at_least`. On a terrain
    curriculum, use it to move a robot down a level when it barely got anywhere.

    Args:
        distance: The distance, in meters, the robot didn't reach.
        entity: The entity to measure. Defaults to ``env.robot``.
    """

    def _passes(self, moved: torch.Tensor) -> torch.Tensor:
        return moved < self.distance


"""
Helpers
"""


def _reward_manager(env: GenesisEnv) -> RewardManager:
    """The environment's reward manager, or an error saying one is needed."""
    reward_manager = getattr(env, "managers", {}).get("reward")
    if reward_manager is None:
        raise RuntimeError("This curriculum function needs a RewardManager")
    return reward_manager


def _reward_item(env: GenesisEnv, name: str) -> RewardConfigItem:
    """A reward's config item, by name."""
    reward_manager = _reward_manager(env)
    if name not in reward_manager:
        raise KeyError(
            f"There's no reward named '{name}'. The rewards are {list(reward_manager)!r}"
        )
    return reward_manager[name]
