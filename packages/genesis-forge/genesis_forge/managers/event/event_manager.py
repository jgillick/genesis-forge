from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import genesis as gs
import torch
from deprecated import deprecated, deprecated_params

from genesis_forge.genesis_env import GenesisEnv
from genesis_forge.managers.base import BaseManager
from genesis_forge.managers.config import (
    ConfigItem,
    DurationEventMdpFn,
    EventMdpFn,
    MdpFn,
)

from .config import (
    EventDebugVisualizerConfig,
    IntervalEventConfig,
    ResetEventConfig,
    StartupEventConfig,
)
from .config_item import EventConfigItem
from .event_debug_visualizer import EventDebugVisualizer


class EventManager(BaseManager):
    """
    The Event Manager runs everything that happens to the entities in your environment, in three modes:

    - ``on_startup``: once, when the environment is built.
    - ``on_reset``: every time one or more environments reset. The starting state of an
      episode: an entity's pose, its velocities, per-episode randomization.
    - ``on_interval``: on a per-environment random timer during an episode, like random
      pushes.

    Reset events run in config order, which matters when one event reads the state
    another just set. Interval events each have their own timer, so no order is promised
    between them.

    Setting ``enabled`` to False turns the manager off, in all three modes.

    Args:
        env: The environment instance.
        on_interval: Events that fire on their own timer during an episode.
        on_startup: Events that run once, when the environment is built.
        on_reset: Events that run when one or more environments reset.
        debug_visualizer: Draw the events that support it (see `EventMdpFn.debug_draw`).
                          To see this in camera renders or recorded videos, the camera needs
                          to be created with ``debug=True``.
        debug_visualizer_cfg: The configuration for the debug visualizer.
        cfg: Deprecated. The old name for ``on_interval``.

    Example::

        class MyEnv(ManagedEnvironment):
            def config(self):
                self.event_manager = EventManager(
                    self,
                    on_startup={
                        # Scale foot friction once per environment, for the whole run
                        "friction": {
                            "fn": randomize.friction(
                                entity=self.robot,
                                link_names=".*_foot",
                                ratio_range=(0.7, 1.3),
                            ),
                        },
                    },
                    on_reset={
                        # Place the robot, then the ball relative to where it landed
                        "position": {
                            "fn": reset.position(
                                entity=self.robot,
                                position=(0.0, 0.0, 0.3),
                            ),
                        },
                        "ball": {
                            "fn": reset.relative_position(
                                entity=self.ball,
                                relative_to=self.robot,
                                offset=(0.3, 0.0, 0.0),
                            ),
                        },
                    },
                    on_interval={
                        # Instantly change the robot's velocity every 5-10 seconds
                        "kick": {
                            "fn": events.push_velocity(
                                entity=self.robot,
                                linear={"x": (-0.5, 0.5), "y": (-0.5, 0.5)},
                            ),
                            "interval_range_s": (5.0, 10.0),
                        },
                        # Push the robot with 10-40 newtons, for 0.1-0.3 seconds
                        "shove": {
                            "fn": events.push_force(
                                entity=self.robot,
                                force=(10.0, 40.0),
                            ),
                            "interval_range_s": (4.0, 8.0),
                            "duration_range_s": (0.1, 0.3),
                        },
                    },
                )

    Example - Change an event during training::

        self.event_manager["shove"].interval_range_s = (2.0, 5.0)
        self.event_manager["shove"].fn.force = (20.0, 60.0)
    """

    @deprecated_params("cfg", reason="Use 'on_interval' instead")
    def __init__(
        self,
        env: GenesisEnv,
        *,
        on_startup: dict[str, StartupEventConfig] | None = None,
        on_reset: dict[str, ResetEventConfig] | None = None,
        on_interval: dict[str, IntervalEventConfig] | None = None,
        debug_visualizer: bool = False,
        debug_visualizer_cfg: EventDebugVisualizerConfig | None = None,
        cfg: dict[str, IntervalEventConfig] | None = None,
    ):
        super().__init__(env, type="event")
        self.debug_visualizer = debug_visualizer

        if cfg is not None and on_interval is not None:
            raise ValueError(
                "Pass either 'on_interval' or the deprecated 'cfg', not both."
            )

        # Only interval events need their own item class, for the per-env timers
        self.on_interval: dict[str, EventConfigItem] = self._build_items(
            on_interval if on_interval is not None else cfg or {},
            "interval",
            EventConfigItem,
        )
        self.on_startup: dict[str, ConfigItem] = self._build_items(
            on_startup or {}, "startup", self._build_startup_or_reset_item
        )
        self.on_reset: dict[str, ConfigItem] = self._build_items(
            on_reset or {}, "reset", self._build_startup_or_reset_item
        )

        self._reject_duplicate_names()
        self._reject_a_shared_duration_fn()

        self._has_run_startup = False
        self._visualizer = EventDebugVisualizer(
            env, self.on_interval, debug_visualizer_cfg or {}
        )

    """
    Properties
    """

    @property
    @deprecated(reason="Use 'on_interval' instead")
    def cfg(self) -> dict[str, EventConfigItem]:
        """Deprecated: the interval events, which used to be the only kind."""
        return self.on_interval

    """
    Helpers
    """

    def __getitem__(self, name: str) -> ConfigItem:
        """
        Get an event config item by name, from whichever mode it was configured in.

        This is the base config item, which every mode shares. Reach for
        ``on_interval[name]`` to get at a field only interval events have, such as
        ``interval_range_s``.

        Raises:
            KeyError: No event of any mode has that name.
        """
        for items in (self.on_interval, self.on_reset, self.on_startup):
            if name in items:
                return items[name]
        raise KeyError(name)

    def get_active_interval(self, name: str) -> torch.Tensor:
        """
        Which environments an interval event is active in. Shape is (num_envs,).

        An event is active from the step it fires, through the observations of its last step.
        """
        return self.on_interval[name].active

    def trigger(
        self, name: str, envs_idx: torch.Tensor | Sequence[int] | None = None
    ) -> None:
        """
        Fire an interval event on the next step, without waiting for its timer.
        If the event is already active, it will be restarted.

        Args:
            name: The name of the event.
            envs_idx: The environment ids to fire the event for. All environments, if None.
        """
        item = self.on_interval[name]
        if not self.enabled:
            return
        if envs_idx is None:
            envs_idx = self.env.all_envs_idx
        elif not isinstance(envs_idx, torch.Tensor):
            envs_idx = torch.as_tensor(envs_idx, device=gs.device, dtype=torch.long)
        item.trigger(envs_idx)

    """
    Operations
    """

    def build(self):
        """
        Build the event function classes, and run the startup events.

        Startup events run here, once, after every manager has been built, so they see a
        fully configured environment and their effect is in place before the first reset.
        """
        for item in self.on_interval.values():
            item.build()
        for item in self.on_startup.values():
            item.build()
        for item in self.on_reset.values():
            item.build()

        self.run_startup_events()

    def run_startup_events(self):
        """
        Run the ``on_startup`` events once, for every environment, in config order.

        Called by `build`. Calling it again is a no-op, so a randomization that is
        meant to hold for the whole run cannot be applied twice. A manager that is not
        ``enabled`` when it is built runs none of them.
        """
        if not self.enabled or self._has_run_startup or not self.on_startup:
            return
        self._has_run_startup = True

        envs_idx = self.env.all_envs_idx
        for name, item in self.on_startup.items():
            try:
                item.execute(envs_idx=envs_idx)
            except Exception:
                print(f"Error running startup event: '{name}'")
                raise

    def step(self):
        """Run the interval events. Call this right before the simulation step."""
        for name, item in self.on_interval.items():
            try:
                if self.enabled:
                    item.step()
                else:
                    item.stop()
            except Exception:
                print(f"Error running event: '{name}'")
                raise

        if self.debug_visualizer:
            self._visualizer.step()
        else:
            self._visualizer.clear()

    def reset(self, envs_idx: torch.Tensor | None = None):
        """
        One or more environments have been reset.

        This ends the interval events and restarts their timers (`reset_intervals`), and
        clears the per-environment state of every event function, in any mode. The
        ``on_reset`` events themselves are not run here: they run at the point in the
        reset where entity state is written, in `run_reset_events`.
        """
        self.reset_intervals(envs_idx)

        if envs_idx is None:
            envs_idx = self.env.all_envs_idx
        # A startup or reset function keeps per-environment buffers of its own, and
        # reset_intervals only reaches the interval items
        for items in (self.on_startup, self.on_reset):
            for item in items.values():
                item.reset(envs_idx)

    def reset_intervals(self, envs_idx: torch.Tensor | None = None):
        """
        End the interval events for the given environments, and restart their timers.

        This runs early in the reset, so anything an ending event restores can be
        overridden by the managers that set the episode's starting state. The
        ``on_reset`` events themselves run later, in `run_reset_events`.
        """
        if envs_idx is None:
            envs_idx = self.env.all_envs_idx
        for item in self.on_interval.values():
            item.reset(envs_idx)
        if self.debug_visualizer:
            self._visualizer.reset(envs_idx)

    def run_reset_events(self, envs_idx: torch.Tensor | None = None):
        """
        Run the ``on_reset`` events, in config order, for the environments being reset.

        Args:
            envs_idx: The environment ids being reset. All environments, if None.
        """
        if not self.enabled or not self.on_reset:
            return
        if envs_idx is None:
            envs_idx = self.env.all_envs_idx

        for name, item in self.on_reset.items():
            try:
                item.execute(envs_idx=envs_idx)
            except Exception:
                print(f"Error running reset event: '{name}'")
                raise

    """
    Internal methods
    """

    def _build_items(
        self,
        cfg: dict[str, Any],
        mode: str,
        wrap_item: Callable[[Any, GenesisEnv], ConfigItem],
    ) -> dict[str, ConfigItem]:
        """Wrap each config item, naming the event in anything it raises."""
        items = {}
        for name, item in cfg.items():
            try:
                items[name] = wrap_item(item, self.env)
            except (TypeError, ValueError) as e:
                e.add_note(f"In the {mode} event '{name}'")
                raise
        return items

    @staticmethod
    def _build_startup_or_reset_item(
        item: StartupEventConfig | ResetEventConfig, env: GenesisEnv
    ):
        """
        Wrap a startup or reset event config, rejecting a function that cannot run in
        one: a duration event has nothing to drive it here, and a reward is not an event.
        """
        fn = item.get("fn", None)
        if isinstance(fn, MdpFn) and not isinstance(fn, EventMdpFn):
            raise TypeError(
                f"{type(fn).__name__} must be a subclass of EventMdpFn to be used as "
                "an event"
            )
        # A lasting event has nothing to drive its start/step/end outside on_interval
        if isinstance(fn, DurationEventMdpFn):
            raise TypeError(
                f"{type(fn).__name__} is a duration event and only runs in the "
                "'on_interval' config, where a timer gives it a start and an end."
            )
        # Silently ignoring these would read as a timer that never fires
        timing = [k for k in ("interval_range_s", "duration_range_s") if k in item]
        if timing:
            raise ValueError(
                f"{', '.join(timing)} only applies to an 'on_interval' event, where a "
                "timer fires it. A startup or reset event runs at a fixed point."
            )
        return ConfigItem(item, env)

    def _reject_a_shared_duration_fn(self) -> None:
        """
        Refuse one duration event function instance used by two interval events.

        Each event gets its own timer, but the function keeps one set of per-env
        buffers, so whichever event ends first clears the state the other is still
        using, cutting its event short.
        """
        seen: dict[int, str] = {}
        for name, item in self.on_interval.items():
            fn = item.fn
            if not isinstance(fn, DurationEventMdpFn):
                continue
            first = seen.setdefault(id(fn), name)
            if first != name:
                raise ValueError(
                    f"The events '{first}' and '{name}' share one "
                    f"{type(fn).__name__}. A duration event keeps per-environment "
                    f"state, so give each one its own: {type(fn).__name__}(...)"
                )

    def _reject_duplicate_names(self) -> None:
        """
        Refuse a name used in more than one mode.

        Looking an event up by name searches every mode and returns the first match,
        so a duplicate would quietly act on one of the two and never mention the other.
        """
        seen: dict[str, str] = {}
        for mode, items in (
            ("on_interval", self.on_interval),
            ("on_reset", self.on_reset),
            ("on_startup", self.on_startup),
        ):
            for name in items:
                if name in seen:
                    raise ValueError(
                        f"The event '{name}' is configured in both {seen[name]} and "
                        f"{mode}. Looking an event up by name searches every mode, so "
                        "give each event its own name."
                    )
                seen[name] = mode
