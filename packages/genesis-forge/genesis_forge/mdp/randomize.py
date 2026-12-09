"""
Domain randomization events, used by the `EventManager`.

Each one samples per environment, so each of your parallel environments trains a
slightly different robot and the policy learns to work across a range, not one exact
model. Put them in the manager's ``on_startup`` config, where each environment keeps
its own parameters for the whole run::

    EventManager(
        self,
        on_startup={
            "friction": {
                "fn": randomize.friction(link_names=".*_foot", ratio_range=(0.7, 1.3)),
            },
            "mass": {
                "fn": randomize.link_mass(link_names="base", scale_range=(0.9, 1.1)),
            },
            "com": {
                "fn": randomize.link_com(link_names="base", offset_range=0.01),
            },
        },
    )

Every one of these samples against the robot model's own value, never against the value
it last wrote, so running one twice lands in the same distribution rather than drifting
further from the model each time.

Each also works as a reset event, if a task wants the parameter resampled per episode.
Changing mass or friction is not cheap, so prefer startup unless the task needs it.
`link_mass_shift` is the one written for ``on_reset``: it adds mass rather than
scaling it, and can run less often than every episode.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import genesis as gs
import torch

from genesis_forge.genesis_env import GenesisEnv
from genesis_forge.managers import EventMdpFn
from genesis_forge.utils import (
    get_links_com,
    get_links_mass,
    links_by_name_pattern,
    set_links_com_offset,
    set_links_mass,
)

if TYPE_CHECKING:
    from genesis.engine.entities import RigidEntity

Range = float | tuple[float, float]
"""A symmetric ``(-value, value)`` range, or an explicit ``(min, max)`` pair."""


@dataclass(kw_only=True, eq=False)
class LinkRandomizer(EventMdpFn):
    """
    Base class for a randomizer that targets a set of an entity's links.

    `build` resolves the link name patterns, so a subclass that overrides it calls
    ``super().build()`` first and then has ``self._entity``, ``self._links_idx_local``
    and `num_links`. Randomize in ``__call__``, drawing values with
    `sample`::

        @dataclass(kw_only=True, eq=False)
        class my_randomizer(LinkRandomizer):
            value_range: Range = 0.0

            def __call__(self, env: GenesisEnv, envs_idx: torch.Tensor) -> None:
                value = self.sample(self.value_range, envs_idx)
                ...

    Args:
        link_names: The name, or regex pattern, of the link(s) to target. Can also be a
                    list of names/patterns. Defaults to every link.
        entity: The entity to act on. Defaults to ``env.robot``.
    """

    link_names: str | list[str] = ".*"
    entity: RigidEntity | None = None

    def build(self):
        self._entity = self.resolve_entity(self.entity)

        patterns = (
            [self.link_names] if isinstance(self.link_names, str) else self.link_names
        )
        self._links_idx_local: list[int] = []
        for pattern in patterns:
            links = links_by_name_pattern(self._entity, pattern)
            if len(links) == 0:
                raise ValueError(f"No links found with name/pattern '{pattern}'")
            self._links_idx_local.extend(link.idx_local for link in links)
        self._num_links = len(self._links_idx_local)

    @property
    def num_links(self) -> int:
        """How many of the entity's links this randomizer targets."""
        return self._num_links

    def _require_batched_links_info(self, what: str) -> None:
        """
        Fail at build when the scene cannot hold per-environment link properties.

        Without the option, a per-environment value raises from deep inside the solver.
        This names the option instead.
        """
        solver = getattr(self._entity, "solver", None)
        if solver is None:
            return
        # Reading this off the solver raises on Genesis 1.3, which keeps the flag
        # on the options the scene was built with instead.
        batched = getattr(solver, "is_links_info_batched", None)
        if batched is None:
            options = getattr(solver, "_options", None)
            batched = getattr(options, "batch_links_info", True)
        if not batched:
            raise ValueError(
                f"{what} requires the scene to be created with "
                "gs.options.RigidOptions(batch_links_info=True), so each environment "
                "can hold its own link properties."
            )

    def sample(
        self, value_range: Range, envs_idx: torch.Tensor, per_link: bool = True
    ) -> torch.Tensor:
        """
        Sample a value per environment, from ``value_range``.

        Args:
            value_range: An ``(min, max)`` pair, or a single value ``v`` meaning
                         ``(-v, v)``.
            envs_idx: The environments to sample for.
            per_link: Sample independently for each link. When False, one value is drawn
                      per environment and shared across every targeted link.

        Returns:
            Shape ``(len(envs_idx), num_links)``.
        """
        low, high = self._as_range(value_range)
        width = self._num_links if per_link else 1
        sample = torch.empty(
            (len(envs_idx), width), device=gs.device, dtype=gs.tc_float
        ).uniform_(low, high)
        if per_link:
            return sample
        return sample.expand(-1, self._num_links)

    @staticmethod
    def _as_range(value_range: Range) -> tuple[float, float]:
        """``(min, max)`` from a pair, or from a single value read as ``(-v, v)``."""
        if isinstance(value_range, (int, float)):
            value = abs(float(value_range))
            return (-value, value)
        try:
            low, high = value_range
            low, high = float(low), float(high)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Expected a number or a (min, max) pair of numbers, got {value_range!r}"
            ) from error
        if low > high:
            raise ValueError(f"Expected min <= max, got {value_range!r}")
        return (low, high)


@dataclass(kw_only=True, eq=False)
class friction(LinkRandomizer):
    """
    Set the friction of an entity's links to a per-environment ratio of the friction in
    the robot model.

    Args:
        link_names: The name, or regex pattern, of the link(s) to randomize.
                    Can also be a list of names/patterns. Defaults to every link.
        ratio_range: The ``(min, max)`` ratio to scale the model's friction by. 1.0
                     leaves it as the model has it.
        per_link: Give each matched link its own ratio. Defaults to False: one ratio per
                  environment, shared across the links, which is usually what a set of
                  feet on one floor wants.
        entity: The entity to act on. Defaults to ``env.robot``.

    Example::

        "friction": {
            "fn": randomize.friction(link_names=".*_foot", ratio_range=(0.7, 1.3)),
        },

    Tags: randomization, contact
    """

    ratio_range: tuple[float, float] = (1.0, 1.0)
    per_link: bool = False

    def __call__(self, env: GenesisEnv, envs_idx: torch.Tensor) -> None:
        ratio = self.sample(self.ratio_range, envs_idx, per_link=self.per_link)
        self._entity.set_friction_ratio(
            ratio,
            links_idx_local=self._links_idx_local,
            envs_idx=envs_idx,
        )


@dataclass(kw_only=True, eq=False)
class link_mass(LinkRandomizer):
    """
    Scale the inertial mass of an entity's links by a per-environment factor.

    The masses the robot model defines are read once, at build, and every call writes
    ``model mass * scale``.

    Put this in the manager's ``on_startup`` config. For a mass that changes per episode
    use `link_mass_shift` instead: on genesis-world >= 1.4 it has no native mass shift
    to call, so it writes the mass outright, and running this on every reset alongside a
    shift makes the two overwrite each other.

    Requires the scene built with ``RigidOptions(batch_links_info=True)`` so each
    environment can hold its own masses; this raises at build if the option is off. See
    the
    [domain randomization example](https://github.com/jgillick/genesis-forge/blob/main/examples/domain_randomization/environment.py).

    Args:
        link_names: The name, or regex pattern, of the link(s) to scale the mass of.
                    Can also be a list of names/patterns. Defaults to every link.
        scale_range: The ``(min, max)`` factor to scale each link's model mass by.
        per_link: Give each matched link its own factor. Defaults to True. Set False for
                  one factor per environment, shared across the links.
        entity: The entity to act on. Defaults to ``env.robot``.

    Example::

        "mass": {
            "fn": randomize.link_mass(link_names="base", scale_range=(0.9, 1.1)),
        },

    Tags: randomization
    """

    scale_range: tuple[float, float] = (1.0, 1.0)
    per_link: bool = True

    def build(self):
        super().build()
        self._require_batched_links_info("randomize.link_mass")
        # Read the whole entity's model masses, read before anything writes to them. Slicing
        # this means retargeting with link_names cannot re-read a mass already scaled.
        if getattr(self, "_model_mass_of", None) != id(self._entity):
            mass = get_links_mass(self._entity)
            self._all_mass = mass[0] if mass.dim() == 2 else mass
            self._model_mass_of = id(self._entity)
        self._model_mass = self._all_mass[..., self._links_idx_local]

    def __call__(self, env: GenesisEnv, envs_idx: torch.Tensor) -> None:
        scale = self.sample(self.scale_range, envs_idx, per_link=self.per_link)
        set_links_mass(
            self._entity,
            self._model_mass * scale,
            links_idx_local=self._links_idx_local,
            envs_idx=envs_idx,
        )


@dataclass(kw_only=True, eq=False)
class link_mass_shift(LinkRandomizer):
    """
    Add a per-environment mass offset to an entity's links, resampled on every call.

    Where `link_mass` scales the model's mass once at startup, this adds a freshly
    sampled offset each time it runs, which suits a payload the robot carries in one
    episode and not the next. Put it in the event manager's ``on_reset`` config. The offset is
    always measured from the model's mass, and a startup `link_mass` scale still
    applies underneath it.

    Changing mass is slow, whether for one environment or all of them, so doing it on
    every reset can cost training throughput. ``min_step_count_between_reset`` does it
    less often.

    On genesis-world >= 1.4 this needs the scene built with
    ``RigidOptions(batch_links_info=True)`` so each environment can hold its own masses,
    and raises at build if the option is off. See the
    [domain randomization example](https://github.com/jgillick/genesis-forge/blob/main/examples/domain_randomization/environment.py).

    Args:
        link_names: The name, or regex pattern, of the link(s) to shift the mass of.
                    Can also be a list of names/patterns. Defaults to every link.
        mass_range: How much mass to add, in kilograms. A single value ``v`` means
                    ``(-v, v)``.
        min_step_count_between_reset: Skip a call if the mass was changed fewer than this
                                      many steps ago (default 0, change it every call).
                                      Environments that reset during a skipped call keep
                                      the mass they already have.
        per_link: Give each matched link its own shift. Defaults to True. Set False for
                  one shift per environment, shared across the links.
        entity: The entity to act on. Defaults to ``env.robot``.

    Example::

        "mass_shift": {
            "fn": randomize.link_mass_shift(link_names="base", mass_range=(-1.0, 1.0)),
        },

    Tags: randomization
    """

    mass_range: Range = 0.0
    min_step_count_between_reset: int = 0
    per_link: bool = True

    def build(self):
        super().build()
        if (
            not isinstance(self.min_step_count_between_reset, int)
            or self.min_step_count_between_reset < 0
        ):
            raise ValueError(
                f"min_step_count_between_reset must be an int >= 0, got {self.min_step_count_between_reset!r}"
            )
        # Kept across rebuilds, so a param change doesn't cause an early call
        if not hasattr(self, "_last_call_step"):
            self._last_call_step = None

        self._use_mass_shift = hasattr(self._entity, "set_mass_shift")
        if not self._use_mass_shift:
            self._require_batched_links_info("randomize.link_mass_shift")
            # The model masses are read on the first call, not here: a startup
            # randomizer such as randomize.link_mass runs after every build, so reading
            # now would capture the model's masses and discard its scaling.

    def __call__(self, env: GenesisEnv, envs_idx: torch.Tensor) -> None:
        # Skip if the mass was changed too recently
        if (
            self._last_call_step is not None
            and env.step_count - self._last_call_step
            < self.min_step_count_between_reset
        ):
            return
        self._last_call_step = env.step_count

        shift = self.sample(self.mass_range, envs_idx, per_link=self.per_link)

        if self._use_mass_shift:
            self._entity.set_mass_shift(
                shift,
                links_idx_local=self._links_idx_local,
                envs_idx=envs_idx,
            )
            return

        # A startup randomize.link_mass scales each environment separately, so keep
        # every environment's mass and add the shift to each one's own.
        if getattr(self, "_model_mass_of", None) != id(self._entity):
            self._all_mass = get_links_mass(self._entity)
            self._model_mass_of = id(self._entity)
        base = self._all_mass[..., self._links_idx_local]
        if base.dim() == 2:
            base = base[envs_idx]
        set_links_mass(
            self._entity,
            base + shift,
            links_idx_local=self._links_idx_local,
            envs_idx=envs_idx,
        )


@dataclass(kw_only=True, eq=False)
class link_com(LinkRandomizer):
    """
    Offset the center of mass of an entity's links, per environment.

    Each call replaces the offset from the model's center of mass rather than adding to
    it, so running this twice cannot walk the center of mass away from the model. The
    model's own value is read once, at build.

    On Genesis >= 1.4, which sets the center of mass outright, this needs the scene
    built with ``RigidOptions(batch_links_info=True)`` and raises at build without it.
    Earlier versions take a shift that is per-environment either way.

    Args:
        link_names: The name, or regex pattern, of the link(s) to shift. Can also be a
                    list of names/patterns. Defaults to every link.
        offset_range: How far to shift it, in metres, along each axis. A single value
                      ``v`` means ``(-v, v)``. Each axis is sampled separately.
        entity: The entity to act on. Defaults to ``env.robot``.

    Example::

        "com": {
            "fn": randomize.link_com(link_names="base", offset_range=0.01),
        },

    Tags: randomization
    """

    offset_range: Range = 0.0

    def build(self):
        super().build()
        if getattr(self, "_model_com_of", None) != id(self._entity):
            com = get_links_com(self._entity)
            if com is not None and com.dim() == 3:
                com = com[0]
            self._all_com = com
            self._model_com_of = id(self._entity)
        self._model_com = None
        if self._all_com is not None:
            self._model_com = self._all_com[..., self._links_idx_local, :]
        # Require batching for genesis 1.4+
        if self._model_com is not None:
            self._require_batched_links_info("randomize.link_com")

    def __call__(self, env: GenesisEnv, envs_idx: torch.Tensor) -> None:
        low, high = self._as_range(self.offset_range)
        offset = torch.empty(
            (len(envs_idx), self._num_links, 3), device=gs.device, dtype=gs.tc_float
        ).uniform_(low, high)
        set_links_com_offset(
            self._entity,
            offset,
            self._model_com,
            links_idx_local=self._links_idx_local,
            envs_idx=envs_idx,
        )
