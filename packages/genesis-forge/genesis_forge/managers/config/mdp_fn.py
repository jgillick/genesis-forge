from __future__ import annotations

import dataclasses
import functools
import inspect
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from deprecated import deprecated

if TYPE_CHECKING:
    import torch
    from genesis.engine.entities import RigidEntity

    from genesis_forge.genesis_env import GenesisEnv
    from genesis_forge.managers.entity_manager import EntityManager


# Distinguishes "argument not passed" from a legitimate None or empty tensor
_MISSING = object()


@dataclass(kw_only=True, eq=False)
class MdpFn:
    """
    Base class for an MDP function whose parameters are typed dataclass fields.

    Example - A reward function that targets a height::

        @dataclass(kw_only=True, eq=False)
        class base_height(MdpFn):
            target_height: float = 0.3
            entity: RigidEntity | None = None

            def build(self):
                self._entity = self.resolve_entity(self.entity)

            def __call__(self, env: GenesisEnv) -> torch.Tensor:
                pos = self._entity.get_pos()
                return torch.square(pos[:, 2] - self.target_height)

    Used in a manager config, and adjusted mid-training by a curriculum::

        self.reward_manager = RewardManager(self, cfg={
            "height": {
                "weight": -50.0,
                "fn": base_height(target_height=0.3),
            },
        })

    Change the reward param at runtime::

        self.reward_manager["height"].fn.target_height = 0.35
    """

    # ClassVars, not fields
    _env: ClassVar[GenesisEnv | None] = None
    _can_build: ClassVar[bool] = False
    _building: ClassVar[bool] = False
    _declared_fields: ClassVar[dict[str, dataclasses.Field]] = {}

    def __init_subclass__(cls, **kwargs) -> None:
        """Enforces the @dataclass decorator on subclasses."""
        super().__init_subclass__(**kwargs)

        # Make sure this class inherits its parents' field() settings, like default_factory.
        # A parent loses them if it has its own @dataclass decorator, because that makes it a
        # dataclass a second time: first here, and then again by the decorator. So put back
        # the settings that were saved the first time.
        for base in cls.__mro__[1:]:
            declared = base.__dict__.get("_declared_fields")
            if declared:
                base.__dataclass_fields__.update(declared)

        dataclasses.dataclass(kw_only=True, eq=False)(cls)
        cls._declared_fields = dict(cls.__dataclass_fields__)

    """
    Properties
    """

    @property
    def env(self) -> GenesisEnv:
        """
        The environment this function is bound to.
        """
        if self._env is None:
            raise RuntimeError(
                f"{type(self).__name__} is not bound to an environment yet. "
                "It needs to be set via the context method."
            )
        return self._env

    """
    Helpers
    """

    def resolve_entity(
        self,
        entity: RigidEntity | None,
        entity_manager: EntityManager | None = None,
    ) -> RigidEntity:
        """
        Resolve the entity object from one of the args, or env.robot.
        Throw an error if no entity can be resolved.

        Args:
            entity: The declared param's value, which may be None.
            entity_manager: A deprecated ``entity_manager`` param, if the function still
                            has one. The entity it holds is used when ``entity`` is None.

        Returns:
            The entity to act on.

        Raises:
            RuntimeError: Nothing named an entity, and the env has no robot.
        """
        if entity_manager is not None:
            warnings.warn(
                f"The 'entity_manager' param of {type(self).__name__} is deprecated. "
                "Pass 'entity' instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            if entity is None:
                entity = entity_manager.entity
        if entity is None:
            # Where a config that named no entity has always resolved to
            entity = getattr(self.env, "robot", None)
        if entity is None:
            raise RuntimeError(
                f"{type(self).__name__} was given no entity. Pass it explicitly: "
                f"{type(self).__name__}(entity=...)"
            )
        return entity

    """
    Public implementation API
    """

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        """
        The function execution entry point, which calculates a value for every environment.

        Args:
            env: The Genesis Forge environment.

        Returns:
            torch.Tensor: Shape ``(num_envs,)`` for rewards and terminations,
                                ``(num_envs, N)`` for observations.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement __call__(self, env)"
        )

    def build(self) -> None:
        """
        Build/rebuild any state or buffers necessary for the function call.

        Called once by the manager during the environment build phase, and again after
        any param is changed. Must be idempotent -- it is safe to call any number of
        times, and re-deriving from scratch is the expected implementation.
        """

    def reset(self, envs_idx: torch.Tensor) -> None:
        """
        Called every time one or more environments reset.

        Args:
            envs_idx: The environment ids being reset.
        """

    """
    Runtime param changes
    """

    def update(self, **params: Any) -> None:
        """
        Change several params at once, rebuilding only once.

        Assigning params one at a time rebuilds once per assignment and exposes
        `build` to a partially updated param set. Use this when a curriculum
        changes more than one param together.

        Args:
            **params: Declared param names and their new values.

        Raises:
            AttributeError: If a name is not a declared param.
        """
        if not params:
            return

        # Check if we're trying to set unknown params
        unknown = sorted(set(params) - self._param_names())
        if unknown:
            raise AttributeError(f"{type(self).__name__} has no param(s) {unknown!r}. ")

        # Set the param values, bypassing the rebuild hook for each value, and then rebuild once at the end
        for name, value in params.items():
            object.__setattr__(self, name, value)

        if self._can_build:
            self.safe_build()

    """
    Lifecycle, driven by the manager
    """

    def context(self, env: GenesisEnv) -> None:
        """
        Store the environment this function is bound to.

        Called by the manager during the environment build phase.

        Override to store additional values.
        """
        object.__setattr__(self, "_env", env)

    def safe_build(self) -> None:
        """
        Run `build` with re-entrancy guarded, so a build that assigns one of its
        own declared fields does not create an infinite build loop.
        """
        object.__setattr__(self, "_building", True)
        try:
            self.build()
        finally:
            object.__setattr__(self, "_building", False)
        object.__setattr__(self, "_can_build", True)

    """
    Internal methods
    """

    @classmethod
    def _param_names(cls) -> frozenset[str]:
        """The declared param names, excluding ClassVars and other non-field attributes."""
        cached = cls.__dict__.get("_param_names_cache")
        if cached is None:
            cached = frozenset(f.name for f in dataclasses.fields(cls))
            cls._param_names_cache = cached
        return cached

    def __setattr__(self, name: str, value: Any) -> None:
        """Rebuild when a param changes."""
        super().__setattr__(name, value)
        if self._can_build and not self._building and name in self._param_names():
            self.safe_build()


@dataclass(kw_only=True, eq=False)
class EventMdpFn(MdpFn):
    """
    Base class for an event, used by the `EventManager` in any of its three
    modes: startup, reset or interval.

    For an interval event that lasts for a length of time, see
    `DurationEventMdpFn`.

    Example - Suddenly stop an entity::

        @dataclass(kw_only=True, eq=False)
        class stop_moving(EventMdpFn):
            entity: RigidEntity | None = None

            def build(self):
                self._entity = self.resolve_entity(self.entity)

            def __call__(self, env, envs_idx):
                self._entity.zero_all_dofs_velocity(envs_idx)
    """

    def __call__(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, env: GenesisEnv, envs_idx: torch.Tensor
    ) -> None:
        """
        Called when the event fires.

        Args:
            env: The Genesis Forge environment.
            envs_idx: The environment ids the event fired for.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement __call__(self, env, envs_idx)"
        )

    def debug_draw(self, envs_idx: torch.Tensor) -> list[Any]:
        """
        Optional: draw this event, when the `EventManager` debug visualizer is enabled.

        Called each time the visualizer renders. Short events stay visible for a moment after they
        end (``min_display_s``), so don't use anything that you clear in ``end()``.

        The easiest way to draw is with a marker from `genesis_forge.debug`, created once
        and updated here with ``visible`` set to the environments in ``envs_idx``. ``envs_idx``
        can be empty, which hides the marker.

        Args:
            envs_idx: The environment ids to draw the event in. Can be empty.

        Returns:
            Any other debug objects that were drawn (``scene.draw_debug_*``), which will be
            removed by the manager before the next render. Return an empty list when drawing
            with markers.
        """
        return []


@dataclass(kw_only=True, eq=False)
class DurationEventMdpFn(EventMdpFn):
    """
    Base class for an event that lasts for a length of time, used by the `EventManager`.

    Implement at least one of `start`, `step`, or `end`. The event's config
    must include a ``duration_range_s``.

    Example - A constant upward force, while the event is active::

        @dataclass(kw_only=True, eq=False)
        class lift(DurationEventMdpFn):
            entity: RigidEntity | None = None
            force: float = 10.0

            def build(self):
                self._entity = self.resolve_entity(self.entity)
                self._force = torch.zeros((self.env.num_envs, 1, 3), device=gs.device)
                self._force[:, :, 2] = self.force

            def step(self, envs_idx):
                apply_external_wrench(
                    self._entity,
                    links_idx_local=[0],  # base link
                    envs_idx=envs_idx,
                    force=self._force[envs_idx],
                )
    """

    def __call__(self, env: GenesisEnv, envs_idx: torch.Tensor) -> None:
        """Not used by duration events. Implement `start` instead."""
        raise NotImplementedError(
            f"{type(self).__name__} is a duration event, which is run with "
            "start(), step(), and end() instead of __call__()"
        )

    def start(self, envs_idx: torch.Tensor) -> None:
        """
        Called once, when the event fires.

        Args:
            envs_idx: The environment ids the event fired for.
        """

    def step(self, envs_idx: torch.Tensor) -> None:
        """
        Called on every step the event is active, including the one it fires on.

        Args:
            envs_idx: The environment ids the event is active in.
        """

    def end(self, envs_idx: torch.Tensor) -> None:
        """
        Called once, when the event is over or the environment resets during the event.

        Args:
            envs_idx: The environment ids the event ended in.
        """


@dataclass(kw_only=True, eq=False)
class CurriculumMdpFn(MdpFn):
    """
    Base class for a `CurriculumManager` change made for every environment at once, like
    a reward weight.

    It runs at the start of each training iteration (see `GenesisEnv.iteration`), when its
    ``when`` condition is true, if it has one. For a change made to each environment
    separately, like its terrain level, see `PerEnvCurriculumMdpFn`.

    Example - Lengthen the episodes over training::

        @dataclass(kw_only=True, eq=False)
        class episode_length(CurriculumMdpFn):
            iterations: dict[int, float]

            def __call__(self, env):
                stage = curriculum.current_stage(self.iterations, env.iteration)
                if stage is not None:
                    env.set_max_episode_length(self.iterations[stage])
    """

    per_env: ClassVar[bool] = False
    """Whether this changes each environment separately, at the end of its episode."""

    def __call__(self, env: GenesisEnv) -> None:  # pyright: ignore[reportIncompatibleMethodOverride]
        """
        Called once per training iteration, when the ``when`` condition allows.

        Args:
            env: The Genesis Forge environment.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement __call__(self, env)"
        )

    def logging_values(self) -> dict[str, float | torch.Tensor]:
        """
        Optional. Return the values to log for this change, like the weight it sets.

        The `CurriculumManager` logs them as ``"Curriculum / <item name> / <key>"``.
        """
        return {}


@dataclass(kw_only=True, eq=False)
class PerEnvCurriculumMdpFn(CurriculumMdpFn):
    """
    Base class for a `CurriculumManager` change made to each environment separately, like
    the terrain level it trains on.

    It runs for the environments whose episodes just ended, before any of their episode
    data is cleared, so it can check how those episodes went with
    `RewardManager.episode_mean_reward_for_envs` or `TerminationManager.terminated`.
    """

    per_env: ClassVar[bool] = True

    def __call__(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, env: GenesisEnv, envs_idx: torch.Tensor
    ) -> None:
        """
        Called for the environments whose episodes just ended.

        Args:
            env: The Genesis Forge environment.
            envs_idx: The environments whose episodes just ended, and whose ``when``
                      condition is true, if the item has one.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement __call__(self, env, envs_idx)"
        )


@deprecated(
    reason="Subclass EventMdpFn, declare entity as a param, and change "
    "__call__(self, env, entity, envs_idx) to __call__(self, env, envs_idx)"
)
@dataclass(kw_only=True, eq=False)
class ResetMdpFn(EventMdpFn):
    """
    Deprecated: subclass `EventMdpFn` instead, declare ``entity`` as a param, and
    change ``__call__(self, env, entity, envs_idx)`` to ``__call__(self, env,
    envs_idx)``.

    Subclassing it still works: it declares ``entity`` for you, resolves it before
    `build`, and adapts a three-argument ``__call__``.
    """

    entity: RigidEntity | None = None

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        warnings.warn(
            f"{cls.__name__} subclasses ResetMdpFn, which is deprecated. Subclass "
            "EventMdpFn instead, declare the entity as a param "
            "(entity: RigidEntity | None = None) and change __call__(self, env, "
            "entity, envs_idx) to __call__(self, env, envs_idx).",
            DeprecationWarning,
            # 2, not 3: __init_subclass__ runs from type.__new__ in C, which leaves no
            # Python frame, so level 2 is the user's own class statement.
            stacklevel=2,
        )
        cls._adapt_legacy_call()

    @classmethod
    def _adapt_legacy_call(cls) -> None:
        """
        Wrap a three-argument ``__call__(self, env, entity, envs_idx)`` so the manager's
        two-argument call reaches it with the resolved entity in the middle.

        Only a ``__call__`` written directly on this class, taking exactly
        ``(self, env, entity, envs_idx)``, is adapted. A signature with ``*args``,
        ``**kwargs`` or keyword-only parameters is left alone.
        """
        call = cls.__dict__.get("__call__")
        if call is None:
            return
        try:
            params = list(inspect.signature(call).parameters.values())
        except (TypeError, ValueError):
            return
        positional = inspect.Parameter.POSITIONAL_OR_KEYWORD
        if len(params) != 4 or any(p.kind is not positional for p in params):
            return
        if params[2].name != "entity":
            return

        @functools.wraps(call)
        def shim(self, env: GenesisEnv, *args, **kwargs):
            # A ConfigItem calls (env, envs_idx=...) by keyword, while a subclass
            # chaining up with super().__call__(env, entity, envs_idx) passes them
            # positionally. Accept either, in that order.
            entity = kwargs.pop("entity", _MISSING)
            envs_idx = kwargs.pop("envs_idx", _MISSING)
            if kwargs:
                raise TypeError(
                    f"{type(self).__name__}.__call__() got an unexpected keyword "
                    f"argument {next(iter(kwargs))!r}"
                )
            args = (*args, *(a for a in (entity, envs_idx) if a is not _MISSING))
            if len(args) == 2:
                return call(self, env, *args)
            (envs_idx,) = args
            return call(self, env, self.entity, envs_idx)

        cls.__call__ = shim

    def safe_build(self) -> None:
        """Resolve ``entity`` before building, the way the EntityManager used to."""
        entity = self.resolve_entity(self.entity)
        # object.__setattr__ so resolving the param does not trigger a rebuild.
        # Subclasses of this deprecated base read the entity off _entity.
        object.__setattr__(self, "entity", entity)
        object.__setattr__(self, "_entity", entity)
        super().safe_build()
