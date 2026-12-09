from __future__ import annotations

from collections.abc import Callable
from typing import NotRequired, TypedDict

from genesis_forge.managers.config import ConfigItemDict, EventMdpFn

TimeRange = float | tuple[float, float]
"""A fixed time, or a (min, max) range to randomize within, in seconds."""


class StartupEventConfig(ConfigItemDict):
    """
    Defines a startup event, which runs once when the environment is built.
    """

    fn: (
        Callable[..., None] | EventMdpFn
    )  # pyright: ignore[reportIncompatibleVariableOverride]
    """
    What to do when the environment is built: a constructed EventMdpFn, or a plain
    function called as ``fn(env, envs_idx, **params)`` with every environment's id.
    """


class ResetEventConfig(ConfigItemDict):
    """
    Defines a reset event, which runs every time one or more environments reset.

    Reset events establish the starting state of an episode: an entity's pose, its
    velocities, per-episode randomization. They run at the point in the reset where
    entity state is set, after the interval timers have been cleared.

    They run in config order, which matters when one event places an entity relative to
    another: it has to be written after the event it reads.
    """

    fn: (
        Callable[..., None] | EventMdpFn
    )  # pyright: ignore[reportIncompatibleVariableOverride]
    """
    What to do on reset: a constructed EventMdpFn, or a plain function called as
    ``fn(env, envs_idx, **params)``, where ``envs_idx`` holds the ids of the
    environments being reset.
    """


class IntervalEventConfig(ConfigItemDict):
    """
    Defines an interval event, which runs on its own random timer during an episode.

    Each environment keeps its own timer, so pushes and kicks don't arrive in lockstep.
    An entry with no ``interval_range_s`` has no timer at all and only fires when
    :meth:`EventManager.trigger` asks for it.
    """

    fn: (
        Callable[..., None] | EventMdpFn
    )  # pyright: ignore[reportIncompatibleVariableOverride]
    """
    What to do when the event fires: a constructed EventMdpFn or DurationEventMdpFn, or a
    plain function. A plain function is called as ``fn(env, envs_idx, **params)``, where
    ``envs_idx`` holds the ids of the environments the event fired for and ``params``
    comes from the item's params dictionary.
    """

    interval_range_s: NotRequired[TimeRange | None]
    """
    The time to wait before the event fires, counted from the environment's reset or the
    end of its previous event. A (min, max) tuple is sampled separately for each
    environment, every time. Leave it out to only fire it with :meth:`EventManager.trigger`.
    """

    duration_range_s: NotRequired[TimeRange]
    """
    How long the event lasts, rounded to whole steps. A (min, max) tuple is sampled each
    time the event fires. Required for a DurationEventMdpFn, and not allowed for anything else.
    """


EventConfig = IntervalEventConfig
"""
Deprecated alias of :class:`IntervalEventConfig`.

When :class:`EventManager` only ran interval events, this was the only event config
there was. It is the same type, kept so existing annotations keep importing.
"""


class EventDebugVisualizerConfig(TypedDict):
    """Defines the configuration for the event debug visualizer."""

    min_display_s: NotRequired[float]
    """The shortest time to show an event, in seconds, so that very short events can be seen"""

    ##
    # DEPRECATED
    #
    envs_idx: NotRequired[list[int] | None]
    """Deprecated: events are drawn in every rendered environment"""

    fps: NotRequired[int]
    """Deprecated: events are drawn on every step"""


DEFAULT_VISUALIZER_CONFIG: EventDebugVisualizerConfig = {
    "min_display_s": 0.3,
}
