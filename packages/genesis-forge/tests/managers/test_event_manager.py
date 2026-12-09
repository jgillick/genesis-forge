"""Behavior of EventManager: per-environment timers, durations, manual triggers, and
the start/step/end lifecycle of its functions. No Genesis scene is built.

The env's dt is 0.02, so 0.1 seconds is 5 steps.
"""

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from genesis_forge.managers import DurationEventMdpFn, EventManager, EventMdpFn, MdpFn


@dataclass(kw_only=True, eq=False)
class recorder(DurationEventMdpFn):
    """Records which envs each hook was called for."""

    log: list = field(default_factory=list)

    def start(self, envs_idx):
        self.log.append(("start", envs_idx.tolist()))

    def step(self, envs_idx):
        self.log.append(("step", envs_idx.tolist()))

    def end(self, envs_idx):
        self.log.append(("end", envs_idx.tolist()))

    def reset(self, envs_idx):
        self.log.append(("reset", envs_idx.tolist()))


@dataclass(kw_only=True, eq=False)
class instant(EventMdpFn):
    def __call__(self, env, envs_idx):
        pass


@dataclass(kw_only=True, eq=False)
class not_an_event(MdpFn):
    def __call__(self, env):
        return torch.zeros(env.num_envs)


def make(env, fn=None, interval_range_s=None, **cfg):
    """A recorder event lasts for a single step, unless a duration is passed."""
    if fn is None:
        fn = recorder()
        cfg.setdefault("duration_range_s", 0.02)
    event: Any = {"fn": fn, "interval_range_s": interval_range_s, **cfg}
    mgr = EventManager(env, on_interval={"e": event})
    mgr.build()
    return mgr, fn


def steps(mgr, count):
    for _ in range(count):
        mgr.step()


ALL = [0, 1, 2, 3]


"""
Timers
"""


def test_fires_after_the_interval(env):
    mgr, fn = make(env, interval_range_s=0.1)
    steps(mgr, 4)
    assert fn.log == []
    mgr.step()
    assert fn.log == [("start", ALL), ("step", ALL)]


def test_the_interval_is_counted_from_the_end_of_the_event(env):
    mgr, fn = make(env, interval_range_s=0.1, duration_range_s=0.06)
    active = []
    for _ in range(14):
        mgr.step()
        active.append(int(mgr.get_active_interval("e")[0]))
    # A 5-step wait after the reset, 3 active, then the same 5-step wait counted from
    # the step it ended on
    assert active == [0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1]


def test_an_instant_event_fires_once_per_interval(env):
    fired = []
    mgr, _ = make(
        env, fn=lambda env, envs_idx: fired.append(len(fired)), interval_range_s=0.04
    )
    steps(mgr, 8)
    assert len(fired) == 4


def test_an_instant_event_can_fire_every_step(env):
    fired = []
    mgr, _ = make(
        env, fn=lambda env, envs_idx: fired.append(len(fired)), interval_range_s=0.02
    )
    steps(mgr, 5)
    assert len(fired) == 5


def test_an_idle_trigger_only_event_skips_its_step(env):
    mgr, fn = make(env)
    item = mgr["e"]
    item._masks_to_idx = None  # would fail if called
    steps(mgr, 3)
    mgr.reset_intervals(torch.tensor([0, 1]))
    assert fn.log == [("reset", [0, 1])]


def test_intervals_are_sampled_per_environment_within_the_range(env):
    env.num_envs = 500
    fired = []
    mgr, _ = make(
        env,
        fn=lambda env, envs_idx: fired.append(envs_idx),
        interval_range_s=(0.1, 0.2),
    )
    steps(mgr, 4)
    assert fired == []
    steps(mgr, 6)
    first = torch.cat(fired)
    assert len(fired) > 1
    assert first.unique().numel() == 500


def test_durations_are_sampled_per_environment_within_the_range(env):
    env.num_envs = 500
    mgr, _ = make(env, duration_range_s=(0.1, 0.2))
    mgr.trigger("e")
    active_steps = torch.zeros(500)
    for _ in range(12):
        mgr.step()
        active_steps += mgr.get_active_interval("e")
    assert active_steps.min() >= 5
    assert active_steps.max() <= 10
    assert active_steps.unique().numel() > 1


def test_a_changed_interval_is_used_for_the_next_wait(env):
    mgr, fn = make(env, interval_range_s=0.1)
    mgr["e"].interval_range_s = 0.04
    steps(mgr, 4)
    assert fn.log == []
    steps(mgr, 1)  # fires
    fn.log.clear()
    steps(mgr, 2)  # ends on the first step of the 2-step wait, then fires
    assert fn.log == [("end", ALL), ("start", ALL), ("step", ALL)]


def test_an_interval_can_be_turned_off_and_on(env):
    mgr, fn = make(env, interval_range_s=0.04)
    mgr["e"].interval_range_s = None
    steps(mgr, 10)
    assert fn.log == []
    mgr["e"].interval_range_s = 0.04
    steps(mgr, 2)
    assert fn.log[0] == ("start", ALL)


"""
Function lifecycle
"""


def test_start_is_called_once_and_step_every_active_step(env):
    mgr, fn = make(env, duration_range_s=0.06)
    mgr.trigger("e", [1, 2])
    steps(mgr, 5)
    assert fn.log == [
        ("start", [1, 2]),
        ("step", [1, 2]),
        ("step", [1, 2]),
        ("step", [1, 2]),
        ("end", [1, 2]),
    ]


def test_plain_functions_receive_their_params(env):
    calls = []

    def fn(env, envs_idx, size):
        calls.append((envs_idx.tolist(), size))

    mgr = EventManager(
        env, cfg={"e": {"fn": fn, "params": {"size": 3}, "interval_range_s": None}}
    )
    mgr.build()
    mgr.trigger("e", [2])
    mgr.step()
    assert calls == [([2], 3)]


"""
Reset and disable
"""


def test_reset_ends_active_events_only_in_the_reset_envs(env):
    mgr, fn = make(env, duration_range_s=1.0)
    mgr.trigger("e", [0, 1])
    mgr.step()
    fn.log.clear()
    mgr.reset_intervals(torch.tensor([1, 2]))
    assert fn.log == [("end", [1]), ("reset", [1, 2])]
    assert mgr.get_active_interval("e").tolist() == [True, False, False, False]


def test_reset_restarts_the_wait(env):
    mgr, fn = make(env, interval_range_s=0.1)
    steps(mgr, 4)
    mgr.reset_intervals(torch.tensor([0]))
    mgr.step()
    assert fn.log[1] == ("start", [1, 2, 3])


def test_reset_discards_a_pending_trigger(env):
    mgr, fn = make(env)
    mgr.trigger("e")
    mgr.reset_intervals(torch.tensor([0, 1, 2]))
    mgr.step()
    assert ("start", [3]) in fn.log


def test_disabling_ends_events_pauses_timers_and_ignores_triggers(env):
    mgr, fn = make(env, interval_range_s=0.1, duration_range_s=1.0)
    steps(mgr, 3)
    mgr.trigger("e", [0])
    mgr.step()
    mgr.enabled = False
    fn.log.clear()
    mgr.trigger("e")
    steps(mgr, 20)
    assert fn.log == [("end", [0])]
    mgr.enabled = True
    mgr.step()
    # The rest had one step left to wait
    assert fn.log[1] == ("start", [1, 2, 3])


"""
Triggers
"""


def test_trigger_restarts_an_active_event(env):
    mgr, fn = make(env, duration_range_s=0.06)
    mgr.trigger("e", [0])
    steps(mgr, 2)
    fn.log.clear()
    mgr.trigger("e", [0])
    mgr.step()
    assert fn.log == [("end", [0]), ("start", [0]), ("step", [0])]
    steps(mgr, 2)
    assert mgr.get_active_interval("e")[0]
    mgr.step()
    assert not mgr.get_active_interval("e")[0]


def test_trigger_an_unknown_event(env):
    mgr, _ = make(env)
    with pytest.raises(KeyError):
        mgr.trigger("nope")


"""
Config validation
"""


@pytest.mark.parametrize("fn", [instant(), lambda env, envs_idx: None])
def test_instant_functions_reject_a_duration(env, fn):
    with pytest.raises(ValueError, match="DurationEventMdpFn"):
        make(env, fn=fn, duration_range_s=0.1)


def test_duration_functions_require_a_duration(env):
    with pytest.raises(ValueError, match="duration_range_s is required"):
        make(env, fn=recorder())


def test_a_duration_cannot_be_removed_at_runtime(env):
    mgr, _ = make(env)
    with pytest.raises(ValueError, match="duration_range_s is required"):
        mgr["e"].duration_range_s = None


def test_a_duration_function_with_call_is_rejected(env):
    class bad(DurationEventMdpFn):
        def __call__(self, env, envs_idx):
            pass

    with pytest.raises(TypeError, match=r"Implement start\(\)"):
        make(env, fn=bad(), duration_range_s=0.1)


def test_a_duration_function_must_implement_something(env):
    class bad(DurationEventMdpFn):
        pass

    with pytest.raises(TypeError, match="at least one"):
        make(env, fn=bad(), duration_range_s=0.1)


def test_an_instant_function_must_implement_call(env):
    class bad(EventMdpFn):
        def step(self, envs_idx):
            pass

    with pytest.raises(TypeError, match=r"must implement __call__\(\)"):
        make(env, fn=bad())


def test_an_instant_function_is_called_once_and_active_for_one_step(env):
    calls = []

    class kick(EventMdpFn):
        def __call__(self, env, envs_idx):
            calls.append(envs_idx.tolist())

    mgr, _ = make(env, fn=kick())
    mgr.trigger("e", [3])
    mgr.step()
    assert mgr.get_active_interval("e").tolist() == [False, False, False, True]
    mgr.step()
    assert not mgr.get_active_interval("e").any()
    assert calls == [[3]]


def test_without_an_interval_it_only_fires_when_triggered(env):
    fired = []
    mgr = EventManager(
        env,
        on_interval={
            "e": {"fn": lambda env, envs_idx: fired.append(envs_idx.tolist())}
        },
    )
    mgr.build()
    steps(mgr, 100)
    assert fired == []
    mgr.trigger("e", [2])
    mgr.step()
    assert fired == [[2]]
    mgr.reset_intervals()
    steps(mgr, 100)
    assert fired == [[2]]


def test_other_mdp_functions_are_rejected(env):
    with pytest.raises(TypeError, match="EventMdpFn"):
        make(env, fn=not_an_event())


@pytest.mark.parametrize(
    "value", ["fast", (1.0,), (2.0, 1.0), (-1.0, 1.0), 0, (0, float("inf"))]
)
def test_invalid_times_are_rejected(env, value):
    with pytest.raises(ValueError, match="interval_range_s must be"):
        make(env, interval_range_s=value)


"""
Debug visualizer
"""


class FakeScene:
    """Records the debug objects that are currently drawn."""

    def __init__(self, rendered_envs_idx=None):
        self.vis_options = SimpleNamespace(rendered_envs_idx=rendered_envs_idx)
        self.nodes = {}
        self.count = 0

    def draw_debug_mesh(self, mesh):
        self.count += 1
        self.nodes[self.count] = mesh
        return self.count

    def clear_debug_object(self, node):
        del self.nodes[node]


@dataclass(kw_only=True, eq=False)
class drawn_event(EventMdpFn):
    """Draws a plain object for each env."""

    def __call__(self, env, envs_idx):
        pass

    def debug_draw(self, envs_idx):
        return [self.env.scene.draw_debug_mesh(int(i)) for i in envs_idx] + [None]


def make_debug(env, fn=None, enabled=True, rendered_envs_idx=None, **debug_cfg: Any):
    env.scene = FakeScene(rendered_envs_idx)
    visualizer_cfg: Any = debug_cfg
    mgr = EventManager(
        env,
        on_interval={"e": {"fn": fn or drawn_event(), "interval_range_s": None}},
        debug_visualizer=enabled,
        debug_visualizer_cfg=visualizer_cfg,
    )
    mgr.build()
    return mgr


def test_an_event_is_drawn_for_at_least_the_minimum_time(env):
    mgr = make_debug(env, rendered_envs_idx=[1], min_display_s=0.06)
    mgr.trigger("e")
    drawn = []
    for _ in range(5):
        mgr.step()
        drawn.append(list(env.scene.nodes.values()))
    assert drawn == [[1], [1], [1], [], []]


def test_events_are_drawn_in_every_rendered_env_by_default(env):
    mgr = make_debug(env)
    mgr.trigger("e")
    mgr.step()
    assert len(env.scene.nodes) == env.num_envs


def test_reset_removes_the_drawings_in_the_reset_envs(env):
    mgr = make_debug(env)
    mgr.trigger("e")
    mgr.step()
    mgr.reset_intervals(torch.tensor([0, 2]))
    assert len(env.scene.nodes) == 2


def test_debug_visualizer_can_be_turned_off_and_on(env):
    mgr = make_debug(env, enabled=False)
    mgr.trigger("e")
    mgr.step()
    assert env.scene.nodes == {}
    mgr.debug_visualizer = True
    mgr.trigger("e")
    mgr.step()
    assert len(env.scene.nodes) == env.num_envs
    mgr.debug_visualizer = False
    mgr.step()
    assert env.scene.nodes == {}


def test_events_without_debug_draw_are_not_drawn(env):
    mgr = make_debug(env, fn=instant())
    mgr.trigger("e")
    mgr.step()
    assert env.scene.nodes == {}


def test_debug_envs_must_be_rendered(env):
    with pytest.warns(DeprecationWarning, match="envs_idx"):
        mgr = make_debug(env, envs_idx=[1, 2], rendered_envs_idx=[0, 1])
    mgr.trigger("e")
    with pytest.raises(ValueError, match=r"not rendered: \[2\]"):
        mgr.step()


@dataclass(kw_only=True, eq=False)
class marker_event(EventMdpFn):
    """Records the environments it's asked to draw in, like an event that draws with markers."""

    def __call__(self, env, envs_idx):
        pass

    def build(self):
        self.drawn_in: list[list[int]] = []

    def debug_draw(self, envs_idx):
        self.drawn_in.append(envs_idx.tolist())
        return []


def test_an_event_is_asked_to_draw_in_no_envs_once_it_is_over(env):
    fn = marker_event()
    mgr = make_debug(env, fn=fn, rendered_envs_idx=[1], min_display_s=0.02)
    mgr.trigger("e")
    mgr.step()
    mgr.step()
    assert fn.drawn_in == [[1], []]


def test_turning_the_visualizer_off_asks_events_to_draw_in_no_envs_once(env):
    fn = marker_event()
    mgr = make_debug(env, fn=fn, enabled=False)
    mgr.step()  # Never drawn, so there's nothing to hide
    assert fn.drawn_in == []

    mgr.debug_visualizer = True
    mgr.trigger("e")
    mgr.step()
    mgr.debug_visualizer = False
    mgr.step()
    mgr.step()
    assert fn.drawn_in == [[0, 1, 2, 3], []]


def test_reset_of_environments_that_are_not_visualized_does_not_redraw(env):
    mgr = make_debug(env, rendered_envs_idx=[1])
    mgr.trigger("e")
    mgr.step()
    count = env.scene.count
    mgr.reset_intervals(torch.tensor([0, 2]))
    assert env.scene.count == count


def test_debug_rendering_is_throttled_to_the_deprecated_fps(env):
    with pytest.warns(DeprecationWarning, match="fps"):
        mgr = make_debug(env, rendered_envs_idx=[1], fps=25)  # every 2 steps
    mgr.trigger("e")
    drawn = []
    for step in range(4):
        env.step_count = step
        mgr.step()
        drawn.append(env.scene.count)
    assert drawn == [1, 1, 2, 2]


"""
Startup mode
"""


@dataclass(kw_only=True, eq=False)
class counting(EventMdpFn):
    """Records every call, so a startup event can be shown to run exactly once."""

    log: list = field(default_factory=list)

    def __call__(self, env, envs_idx):
        self.log.append(envs_idx.tolist())


def test_a_startup_event_runs_once_at_build_for_every_env(env):
    fn = counting()
    mgr = EventManager(env, on_startup={"friction": {"fn": fn}})
    assert fn.log == []  # construction alone does not run it

    mgr.build()

    assert fn.log == [[0, 1, 2, 3]]


def test_a_startup_event_does_not_run_again_on_a_step_or_a_reset(env):
    """Randomization meant to hold for the whole run must not be re-rolled."""
    fn = counting()
    mgr = EventManager(env, on_startup={"friction": {"fn": fn}})
    mgr.build()

    mgr.step()
    mgr.reset_intervals(torch.tensor([0, 2]))
    mgr.run_reset_events(torch.tensor([0, 2]))
    mgr.run_startup_events()  # even asked for directly

    assert fn.log == [[0, 1, 2, 3]]


def test_startup_events_run_in_config_order(env):
    log = []
    mgr = EventManager(
        env,
        on_startup={
            "first": {"fn": counting(log=log)},
            "second": {"fn": lambda env, envs_idx: log.append("second")},
        },
    )
    mgr.build()

    assert log == [[0, 1, 2, 3], "second"]


def test_a_startup_event_reports_which_entry_failed(env, capsys):
    def boom(env, envs_idx):
        raise ValueError("boom")

    mgr = EventManager(env, on_startup={"friction": {"fn": boom}})

    with pytest.raises(ValueError, match="boom"):
        mgr.build()
    assert "friction" in capsys.readouterr().out


"""
Reset mode
"""


def test_reset_events_run_when_the_environment_asks_not_on_reset(env):
    """reset() clears the interval timers early; the reset events run later, at the
    point the episode's starting state is set."""
    fn = counting()
    mgr = EventManager(env, on_reset={"position": {"fn": fn}})
    mgr.build()

    mgr.reset_intervals(torch.tensor([1, 3]))
    assert fn.log == []

    mgr.run_reset_events(torch.tensor([1, 3]))
    assert fn.log == [[1, 3]]


def test_reset_events_default_to_every_env(env):
    fn = counting()
    mgr = EventManager(env, on_reset={"position": {"fn": fn}})
    mgr.build()

    mgr.run_reset_events()

    assert fn.log == [[0, 1, 2, 3]]


def test_reset_events_run_in_config_order(env):
    """Part of the contract: an event that reads another entity's freshly-set state
    has to be written after the one that sets it."""
    log = []
    mgr = EventManager(
        env,
        on_reset={
            "duck": {"fn": lambda env, envs_idx: log.append("duck")},
            "ball": {"fn": lambda env, envs_idx: log.append("ball")},
        },
    )
    mgr.build()

    mgr.run_reset_events()

    assert log == ["duck", "ball"]


def test_reset_events_do_not_run_while_disabled(env):
    """`enabled` means the whole manager, as it does for every other manager, and as it
    did for the EntityManager on_reset config these events moved off."""
    fn = counting()
    mgr = EventManager(env, on_reset={"position": {"fn": fn}})
    mgr.build()
    mgr.enabled = False

    mgr.run_reset_events()

    assert fn.log == []


def test_startup_events_do_not_run_while_disabled(env):
    fn = counting()
    mgr = EventManager(env, on_startup={"friction": {"fn": fn}})
    mgr.enabled = False

    mgr.build()

    assert fn.log == []


def test_a_reset_event_reports_which_entry_failed(env, capsys):
    def boom(env, envs_idx):
        raise ValueError("boom")

    mgr = EventManager(env, on_reset={"position": {"fn": boom}})
    mgr.build()

    with pytest.raises(ValueError, match="boom"):
        mgr.run_reset_events()
    assert "position" in capsys.readouterr().out


"""
Config validation across the three modes
"""


@pytest.mark.parametrize("mode", ["on_startup", "on_reset"])
def test_a_non_event_mdp_fn_is_rejected_in_every_mode(env, mode):
    with pytest.raises(TypeError, match="EventMdpFn"):
        EventManager(env, **{mode: {"e": {"fn": not_an_event()}}})


@pytest.mark.parametrize(
    "mode,label",
    [
        ("on_interval", "interval"),
        ("on_startup", "startup"),
        ("on_reset", "reset"),
    ],
)
def test_a_bad_entry_says_which_mode_and_name_it_was_in(env, mode, label):
    with pytest.raises(TypeError) as error:
        EventManager(env, **{mode: {"position": {"fn": not_an_event()}}})
    assert f"In the {label} event 'position'" in error.value.__notes__


@pytest.mark.parametrize(
    "first,second",
    [
        ("on_interval", "on_reset"),
        ("on_interval", "on_startup"),
        ("on_reset", "on_startup"),
    ],
)
def test_a_name_used_in_two_modes_is_rejected(env, first, second):
    """Lookup returns the first match, so a reused name would hide one of the two."""
    with pytest.raises(ValueError, match="'shove'"):
        EventManager(
            env,
            **{
                first: {"shove": {"fn": instant()}},
                second: {"shove": {"fn": instant()}},
            },
        )


def test_the_duplicate_name_error_names_both_modes(env):
    """So the fix is obvious without hunting through the config."""
    with pytest.raises(ValueError) as error:
        EventManager(
            env,
            on_reset={"spawn": {"fn": instant()}},
            on_startup={"spawn": {"fn": instant()}},
        )
    assert "on_reset" in str(error.value)
    assert "on_startup" in str(error.value)


def test_two_interval_events_cannot_share_one_duration_function(env):
    """
    Each event has its own timer, but one function instance has one set of per-env
    buffers, so the first event to end would cut the second one short.
    """
    shared = recorder()

    with pytest.raises(ValueError, match="share one recorder"):
        EventManager(
            env,
            on_interval={
                "shove": {
                    "fn": shared,
                    "interval_range_s": 1.0,
                    "duration_range_s": 0.1,
                },
                "nudge": {
                    "fn": shared,
                    "interval_range_s": 2.0,
                    "duration_range_s": 0.1,
                },
            },
        )


def test_the_shared_function_error_names_both_events(env):
    """So the fix is obvious without hunting through the config."""
    shared = recorder()

    with pytest.raises(ValueError) as error:
        EventManager(
            env,
            on_interval={
                "shove": {
                    "fn": shared,
                    "interval_range_s": 1.0,
                    "duration_range_s": 0.1,
                },
                "nudge": {
                    "fn": shared,
                    "interval_range_s": 2.0,
                    "duration_range_s": 0.1,
                },
            },
        )
    assert "'shove'" in str(error.value)
    assert "'nudge'" in str(error.value)


def test_two_interval_events_may_share_an_instant_function(env):
    """An instant event keeps no per-env state between steps, so sharing is harmless."""
    shared = instant()

    mgr = EventManager(
        env,
        on_interval={
            "a": {"fn": shared, "interval_range_s": 1.0},
            "b": {"fn": shared, "interval_range_s": 2.0},
        },
    )

    assert mgr.on_interval["a"].fn is mgr.on_interval["b"].fn


def test_the_deprecated_cfg_argument_is_checked_too(env):
    with pytest.raises(ValueError, match="'shove'"):
        with pytest.deprecated_call():
            EventManager(
                env,
                cfg={"shove": {"fn": instant()}},
                on_reset={"shove": {"fn": instant()}},
            )


def test_two_managers_can_use_the_same_event_name(env):
    """The check is per manager, since a lookup only ever searches one of them."""
    first = EventManager(env, on_reset={"spawn": {"fn": instant()}})
    second = EventManager(env, on_startup={"spawn": {"fn": instant()}})
    assert first["spawn"] is not second["spawn"]


"""
Events across modes share one manager
"""


def test_an_event_is_looked_up_by_name_whatever_mode_it_is_in(env):
    startup, reset_fn, interval = counting(), counting(), instant()
    mgr = EventManager(
        env,
        on_startup={"friction": {"fn": startup}},
        on_reset={"position": {"fn": reset_fn}},
        on_interval={"kick": {"fn": interval, "interval_range_s": 1.0}},
    )
    mgr.build()

    assert mgr["friction"].fn is startup
    assert mgr["position"].fn is reset_fn
    assert mgr["kick"].fn is interval
    with pytest.raises(KeyError):
        mgr["nonexistent"]


def test_every_mode_builds_its_functions(env):
    @dataclass(kw_only=True, eq=False)
    class building(EventMdpFn):
        def build(self):
            self.builds = getattr(self, "builds", 0) + 1

        def __call__(self, env, envs_idx):
            pass

    startup, reset_fn, interval = building(), building(), building()
    mgr = EventManager(
        env,
        on_startup={"a": {"fn": startup}},
        on_reset={"b": {"fn": reset_fn}},
        on_interval={"c": {"fn": interval, "interval_range_s": 1.0}},
    )
    mgr.build()

    assert (startup.builds, reset_fn.builds, interval.builds) == (1, 1, 1)


"""
The deprecated cfg= argument
"""


def test_cfg_still_configures_interval_events(env):
    fn = instant()
    with pytest.warns(DeprecationWarning, match="on_interval"):
        mgr = EventManager(env, cfg={"kick": {"fn": fn, "interval_range_s": 1.0}})
    mgr.build()

    assert mgr["kick"].fn is fn
    with pytest.warns(DeprecationWarning, match="on_interval"):
        assert "kick" in mgr.cfg


def test_cfg_and_on_interval_together_is_an_error(env):
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="not both"):
        EventManager(
            env,
            on_interval={"a": {"fn": instant()}},
            cfg={"b": {"fn": instant()}},
        )


def test_an_old_positional_config_is_rejected(env):
    """Everything but the env is keyword-only, so a stale positional call fails here
    rather than on `.items()` deep inside the constructor."""
    with pytest.raises(TypeError, match="positional"):
        EventManager(env, {"kick": {"fn": instant(), "interval_range_s": 1.0}}, True)


@dataclass(kw_only=True, eq=False)
class counting_with_reset(EventMdpFn):
    """Records calls and resets apart, so the two hooks can be told from each other."""

    log: list = field(default_factory=list)

    def __call__(self, env, envs_idx):
        self.log.append(("call", envs_idx.tolist()))

    def reset(self, envs_idx):
        self.log.append(("reset", envs_idx.tolist()))


def test_a_reset_event_function_gets_its_reset_hook(env):
    """An on_reset function keeps per-environment buffers like any other MdpFn, so the
    manager clears them for the environments that reset."""
    fn = counting_with_reset()
    mgr = EventManager(env, on_reset={"position": {"fn": fn}})
    mgr.build()

    mgr.reset(torch.tensor([1, 3]))

    assert fn.log == [("reset", [1, 3])]


def test_a_startup_event_function_gets_its_reset_hook(env):
    fn = counting_with_reset()
    mgr = EventManager(env, on_startup={"friction": {"fn": fn}})
    mgr.build()
    fn.log.clear()  # drop the startup run itself

    mgr.reset(torch.tensor([2]))

    assert fn.log == [("reset", [2])]


@pytest.mark.parametrize("mode", ["on_startup", "on_reset"])
@pytest.mark.parametrize("key", ["interval_range_s", "duration_range_s"])
def test_interval_timing_is_rejected_outside_on_interval(env, mode, key):
    """Only on_interval entries have a timer, so accepting these and ignoring them
    would read as an event whose timer never fires."""
    with pytest.raises(ValueError, match="only applies to an 'on_interval' event"):
        EventManager(env, **{mode: {"shove": {"fn": instant(), key: (1.0, 2.0)}}})
