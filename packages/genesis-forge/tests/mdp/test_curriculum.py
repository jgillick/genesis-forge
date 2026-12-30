"""
Behavior of the curriculum functions in `genesis_forge.mdp.curriculum`: the values
set at fixed iterations, the increments, the command ranges, the terrain levels and the reward
conditions.

Runs them in a real CurriculumManager on a ManagedEnvironment over an empty scene (the
``make_managed_env`` fixture), so they see the same iteration clock and reward means as
in training.
"""

from dataclasses import dataclass

import pytest
import torch

from genesis_forge.managers import (
    CommandManager,
    CurriculumManager,
    MdpFn,
    RewardManager,
    TerminationManager,
)
from genesis_forge.mdp import curriculum


def build_env(make_managed_env, curriculum_cfg, before=None, rewards=None):
    """
    An env with a "tracking" reward that reads ``env.reward_value``, a "penalty" reward at
    weight -0.1, a termination that ends the episodes where ``env.fell`` is set, and a time
    out that ends them where ``env.timed_out`` is set. Each step is its own iteration.

    ``before(env)`` creates any managers the curriculum needs, ahead of it.
    """

    def configure(env):
        env.reward_value = torch.zeros(env.num_envs)
        env.fell = torch.zeros(env.num_envs, dtype=torch.bool)
        env.timed_out = torch.zeros(env.num_envs, dtype=torch.bool)
        env.reward_manager = RewardManager(
            env,
            cfg={
                "tracking": {"weight": 1.0, "fn": lambda env: env.reward_value},
                "penalty": {
                    "weight": -0.1,
                    "fn": lambda env: torch.ones(env.num_envs),
                },
                **(rewards or {}),
            },
        )
        env.termination_manager = TerminationManager(
            env,
            term_cfg={
                "fell": {"fn": lambda env: env.fell},
                "timeout": {"fn": lambda env: env.timed_out, "time_out": True},
            },
        )
        if before is not None:
            before(env)
        env.curriculum_manager = CurriculumManager(env, cfg=curriculum_cfg(env))

    env = make_managed_env(configure)
    env.steps_per_iteration = 1
    return env


def step(env, times=1):
    for _ in range(times):
        env.step(torch.zeros(env.num_envs, 0))


def end_episodes(env, reward_value, envs=None, fell=None):
    """
    Play a one-step episode with this reward. It times out for ``envs`` (all by default),
    and is terminated for ``fell``.
    """
    env.reward_value[:] = torch.as_tensor(reward_value)
    env.timed_out[envs if envs is not None else slice(None)] = True
    if fell is not None:
        env.timed_out[fell] = False
        env.fell[fell] = True
    step(env)
    env.timed_out[:] = False
    env.fell[:] = False


"""
ValueCurriculumMdpFn
"""


@dataclass(kw_only=True, eq=False)
class episode_length(curriculum.ValueCurriculumMdpFn):
    def __call__(self, env):
        length = self.get_next_value(env.max_episode_length_sec)
        env.set_max_episode_length(length)


@pytest.mark.parametrize(
    "params, expected",
    [
        ({"iterations": {1: 15, 3: 20}}, [15, 15, 20, 20]),
        ({"increment": 5, "limit": 18}, [15, 18, 18, 18]),
    ],
)
def test_a_custom_function_sets_the_next_value(make_managed_env, params, expected):
    env = build_env(
        make_managed_env,
        lambda env: {
            # An item with a `when` first runs at iteration 1, not at the build
            "length": {"fn": episode_length(**params), "when": lambda env: True}
        },
    )
    env.set_max_episode_length(10)
    step(env)  # iteration 0
    lengths = []
    for _ in expected:
        step(env)
        lengths.append(env.max_episode_length_sec)
    assert lengths == expected


"""
Values set at fixed iterations
"""


@pytest.mark.parametrize(
    "iteration, weight",
    [(0, -0.1), (4, -0.1), (5, -0.5), (9, -0.5), (10, -1.0), (99, -1.0)],
)
def test_a_resumed_run_gets_the_latest_value_it_has_reached(
    make_managed_env, iteration, weight
):
    env = build_env(
        make_managed_env,
        lambda env: {
            "w": {
                "fn": curriculum.reward_weight(
                    reward="penalty", iterations={10: -1.0, 5: -0.5}
                )
            }
        },
    )
    env.iteration = iteration
    step(env)
    assert env.reward_manager["penalty"].weight == weight


def test_the_configured_value_holds_until_the_first_iteration_listed(
    make_managed_env,
):
    env = build_env(
        make_managed_env,
        lambda env: {
            "w": {
                "fn": curriculum.reward_weight(reward="penalty", iterations={3: -1.0})
            }
        },
    )
    step(env, 3)  # iterations 0 to 2
    assert env.reward_manager["penalty"].weight == -0.1
    step(env)
    assert env.reward_manager["penalty"].weight == -1.0


def test_a_value_is_set_once_so_another_change_holds_until_the_next_one(
    make_managed_env,
):
    env = build_env(
        make_managed_env,
        lambda env: {
            "w": {
                "fn": curriculum.reward_weight(
                    reward="penalty", iterations={0: -0.1, 5: -1.0}
                )
            }
        },
    )
    env.reward_manager["penalty"].weight = -0.3
    step(env, 4)
    assert env.reward_manager["penalty"].weight == -0.3
    step(env, 2)
    assert env.reward_manager["penalty"].weight == -1.0


@pytest.mark.parametrize("iterations", [{}, {-1: 1.0}, {0.5: 1.0}])
def test_the_keys_must_be_iterations(make_managed_env, iterations):
    with pytest.raises(ValueError, match="iterations"):
        build_env(
            make_managed_env,
            lambda env: {
                "w": {
                    "fn": curriculum.reward_weight(
                        reward="penalty", iterations=iterations
                    )
                }
            },
        )


@pytest.mark.parametrize(
    "params, message",
    [
        ({}, "needs either iterations"),
        ({"limit": 1.0}, "needs either iterations"),
        ({"iterations": {0: 1.0}, "increment": 0.1}, "needs either iterations"),
        ({"iterations": {0: 1.0}, "limit": 1.0}, "only applies to an increment"),
    ],
)
def test_a_change_takes_iterations_or_an_increment(make_managed_env, params, message):
    with pytest.raises(ValueError, match=message):
        build_env(
            make_managed_env,
            lambda env: {
                "w": {"fn": curriculum.reward_weight(reward="penalty", **params)}
            },
        )


def test_an_unknown_reward_is_an_error_at_the_build(make_managed_env):
    with pytest.raises(KeyError, match="no reward named 'penalties'"):
        build_env(
            make_managed_env,
            lambda env: {
                "w": {
                    "fn": curriculum.reward_weight(
                        reward="penalties", iterations={0: 1.0}
                    )
                }
            },
        )


"""
fn_param
"""


@dataclass(kw_only=True, eq=False)
class counting_fn(MdpFn):
    threshold: float = 0.3

    def build(self):
        self.builds = getattr(self, "builds", 0) + 1

    def __call__(self, env):
        return torch.zeros(env.num_envs)


def test_fn_param_sets_a_declared_param_which_rebuilds_the_function(make_managed_env):
    fn = counting_fn()
    build_env(
        make_managed_env,
        lambda env: {
            "t": {
                "fn": curriculum.fn_param(
                    target=fn, param="threshold", iterations={0: 0.5}
                )
            }
        },
        rewards={"counted": {"weight": 1.0, "fn": fn}},
    )
    assert fn.threshold == 0.5
    # Built by the reward manager, then again by the curriculum's change
    assert fn.builds == 2


def test_fn_param_refuses_an_undeclared_param_of_a_function(make_managed_env):
    fn = counting_fn()
    with pytest.raises(AttributeError, match="has no param 'treshold'"):
        build_env(
            make_managed_env,
            lambda env: {
                "t": {
                    "fn": curriculum.fn_param(
                        target=fn, param="treshold", iterations={0: 0.5}
                    )
                }
            },
        )


def test_fn_param_refuses_a_target_that_is_not_an_mdp_function(make_managed_env):
    def before(env):
        env.command = CommandManager(env, range=(0.0, 1.0), resample_time_sec=1.0)

    with pytest.raises(TypeError, match="must be an MDP function, not CommandManager"):
        build_env(
            make_managed_env,
            lambda env: {
                "t": {
                    "fn": curriculum.fn_param(
                        target=env.command,
                        param="resample_time_sec",
                        iterations={0: 2.0},
                    )
                }
            },
            before=before,
        )


@dataclass(kw_only=True, eq=False)
class ranged_fn(MdpFn):
    period_range: tuple[float, float] = (0.4, 0.5)

    def __call__(self, env):
        return torch.zeros(env.num_envs)


@pytest.mark.parametrize(
    "increment, limit, expected",
    [
        (0.05, (0.3, 0.6), (0.3, 0.6)),
        ((0.0, 0.1), (0.3, 0.55), (0.4, 0.55)),
        (0.1, None, (0.2, 0.7)),
    ],
)
def test_an_increment_widens_a_param_range(
    make_managed_env, increment, limit, expected
):
    fn = ranged_fn()
    env = build_env(
        make_managed_env,
        lambda env: {
            "t": {
                "fn": curriculum.fn_param(
                    target=fn, param="period_range", increment=increment, limit=limit
                )
            }
        },
        rewards={"ranged": {"weight": 1.0, "fn": fn}},
    )
    step(env, 2)
    assert fn.period_range == pytest.approx(expected)
    assert env.curriculum_manager["t"].logging_values() == {
        "period_range min": pytest.approx(expected[0]),
        "period_range max": pytest.approx(expected[1]),
    }


@dataclass(kw_only=True, eq=False)
class named_fn(MdpFn):
    mode: str = "fast"

    def __call__(self, env):
        return torch.zeros(env.num_envs)


def test_an_increment_needs_a_number_or_a_range(make_managed_env):
    fn = named_fn()
    with pytest.raises(TypeError, match="a number or a \\(min, max\\) range"):
        build_env(
            make_managed_env,
            lambda env: {
                "t": {"fn": curriculum.fn_param(target=fn, param="mode", increment=1)}
            },
            rewards={"named": {"weight": 1.0, "fn": fn}},
        )


def test_fn_param_rebuilds_once_per_increment_and_stops_at_its_limit(
    make_managed_env,
):
    fn = counting_fn(threshold=0.3)
    env = build_env(
        make_managed_env,
        lambda env: {
            "t": {
                "fn": curriculum.fn_param(
                    target=fn, param="threshold", increment=0.1, limit=0.55
                )
            }
        },
        rewards={"counted": {"weight": 1.0, "fn": fn}},
    )
    # Built by the reward manager, then the item ran once at the curriculum's build
    assert fn.threshold == pytest.approx(0.4)
    assert fn.builds == 2

    # Two more increments reach the limit, and it isn't rebuilt while it stays there
    step(env, 5)
    assert fn.threshold == pytest.approx(0.55)
    assert fn.builds == 4


"""
command_range
"""


def velocity_command(env):
    env.command = CommandManager(
        env,
        range={"lin_vel_x": (-1.0, 1.0), "ang_vel_z": (-0.5, 0.5)},
        resample_time_sec=None,
    )


def test_iterations_change_only_the_ranges_they_name(make_managed_env):
    env = build_env(
        make_managed_env,
        lambda env: {
            "r": {
                "fn": curriculum.command_range(
                    command=env.command,
                    iterations={
                        0: {"lin_vel_x": (-0.2, 0.2)},
                        2: {"ang_vel_z": (-1.0, 1.0)},
                    },
                )
            }
        },
        before=velocity_command,
    )
    assert env.command.range == {"lin_vel_x": (-0.2, 0.2), "ang_vel_z": (-0.5, 0.5)}
    step(env, 3)
    assert env.command.range == {"lin_vel_x": (-0.2, 0.2), "ang_vel_z": (-1.0, 1.0)}


def test_an_unknown_range_is_an_error_at_the_build(make_managed_env):
    with pytest.raises(ValueError, match="no \\['lin_vel_y'\\]"):
        build_env(
            make_managed_env,
            lambda env: {
                "r": {
                    "fn": curriculum.command_range(
                        command=env.command,
                        iterations={0: {"lin_vel_y": (-0.2, 0.2)}},
                    )
                }
            },
            before=velocity_command,
        )


def test_a_single_range_is_set_whole(make_managed_env):
    def before(env):
        env.command = CommandManager(env, range=(0.1, 0.2), resample_time_sec=None)

    env = build_env(
        make_managed_env,
        lambda env: {
            "r": {
                "fn": curriculum.command_range(
                    command=env.command, iterations={0: (0.1, 0.2), 1: (0.0, 0.4)}
                )
            }
        },
        before=before,
    )
    step(env, 2)
    assert env.command.range == (0.0, 0.4)


"""
command_range with an increment
"""


def widening(env, **params):
    return {"speed": {"fn": curriculum.command_range(command=env.command, **params)}}


def test_an_increment_widens_the_named_range_up_to_its_limit(make_managed_env):
    env = build_env(
        make_managed_env,
        lambda env: widening(
            env, increment={"lin_vel_x": 0.3}, limit={"lin_vel_x": 1.5}
        ),
        before=velocity_command,
    )
    step(env, 3)
    assert env.command.range["lin_vel_x"] == pytest.approx((-1.5, 1.5))
    assert env.command.range["ang_vel_z"] == (-0.5, 0.5)
    assert env.curriculum_manager["speed"].logging_values() == {
        "lin_vel_x min": pytest.approx(-1.5),
        "lin_vel_x max": pytest.approx(1.5),
    }


def test_an_increment_takes_a_min_and_max_for_each_range(make_managed_env):
    env = build_env(
        make_managed_env,
        lambda env: widening(
            env,
            increment={"lin_vel_x": (0.0, 0.5), "ang_vel_z": 0.1},
            limit={"lin_vel_x": (-1.0, 2.0)},
        ),
        before=velocity_command,
    )
    step(env, 3)
    assert env.command.range["lin_vel_x"] == pytest.approx((-1.0, 2.0))
    # No limit, so it widens once at the build and at each iteration after the first
    assert env.command.range["ang_vel_z"] == pytest.approx((-0.8, 0.8))


@pytest.mark.parametrize(
    "params, message",
    [
        ({"increment": {"lin_vel_y": 0.1}}, "no \\['lin_vel_y'\\]"),
        ({"increment": 0.1}, "must be a dict"),
        ({"increment": {"lin_vel_x": 0.1}, "limit": 1.0}, "must be a dict"),
        (
            {"increment": {"lin_vel_x": 0.1}, "limit": {"ang_vel_z": 1.0}},
            "has no increment",
        ),
    ],
)
def test_an_increment_must_match_the_named_ranges(make_managed_env, params, message):
    with pytest.raises(ValueError, match=message):
        build_env(
            make_managed_env,
            lambda env: widening(env, **params),
            before=velocity_command,
        )


def single_command(env):
    env.command = CommandManager(env, range=(0.1, 0.2), resample_time_sec=None)


def test_an_increment_widens_a_single_range(make_managed_env):
    env = build_env(
        make_managed_env,
        lambda env: widening(env, increment=0.05, limit=(0.0, 0.3)),
        before=single_command,
    )
    step(env, 5)
    assert env.command.range == pytest.approx((0.0, 0.3))


def test_a_single_range_does_not_take_named_values(make_managed_env):
    with pytest.raises(ValueError, match="can't be a dict"):
        build_env(
            make_managed_env,
            lambda env: widening(env, increment={"lin_vel_x": 0.1}),
            before=single_command,
        )


"""
terrain_level
"""


class FakeTerrainManager:
    """Only the level of each subterrain, like TerrainManager.subterrain_levels"""

    def __init__(self, subterrain_levels):
        self.subterrain_levels = subterrain_levels


def terrain_env(make_managed_env, levels=(0, 1, 2), **params):
    params.setdefault(
        "promote",
        curriculum.reward_at_least(reward="tracking", threshold=0.8),
    )
    params.setdefault(
        "demote",
        curriculum.reward_below(reward="tracking", threshold=0.5),
    )
    fn = curriculum.terrain_level(terrain_manager=FakeTerrainManager(levels), **params)
    env = build_env(make_managed_env, lambda env: {"terrain": {"fn": fn}})
    return env, fn


def test_environments_move_up_or_down_by_how_their_episode_went(make_managed_env):
    env, fn = terrain_env(make_managed_env, start_level=1)
    end_episodes(env, [0.9, 0.6, 0.3, 0.9], envs=[0, 1, 2])
    assert fn.level.tolist() == [2, 1, 0, 1]
    assert fn.subterrain().tolist() == [2, 1, 0, 1]


def test_a_terminated_episode_moves_down(make_managed_env):
    env, fn = terrain_env(make_managed_env, start_level=1)
    end_episodes(env, 0.9, envs=[0, 1], fell=[0])
    assert fn.level.tolist() == [0, 2, 1, 1]


def test_a_terminated_episode_can_be_left_alone(make_managed_env):
    env, fn = terrain_env(make_managed_env, start_level=1, demote_terminated=False)
    end_episodes(env, 0.9, envs=[0], fell=[0])
    assert fn.level.tolist() == [2, 1, 1, 1]


def test_moving_down_from_the_bottom_stays_there(make_managed_env):
    env, fn = terrain_env(make_managed_env)
    end_episodes(env, 0.1)
    assert fn.level.tolist() == [0, 0, 0, 0]


def test_moving_past_the_top_starts_again_on_a_random_level(
    make_managed_env, monkeypatch
):
    env, fn = terrain_env(make_managed_env, start_level=2, demote_terminated=False)
    monkeypatch.setattr(torch, "randint_like", lambda t, high: torch.full_like(t, 1))
    end_episodes(env, 0.9, envs=[0])
    assert fn.level.tolist() == [1, 2, 2, 2]
    assert fn.logging_values()["level_max"] == 2


def test_a_robot_that_should_move_up_and_down_moves_down(make_managed_env):
    def always(env, envs_idx):
        return torch.ones_like(envs_idx, dtype=torch.bool)

    env, fn = terrain_env(
        make_managed_env, start_level=1, promote=always, demote=always
    )
    end_episodes(env, 0.0, envs=[0])
    assert fn.level.tolist() == [0, 1, 1, 1]


def test_each_episode_starts_on_any_subterrain_of_the_level(make_managed_env):
    def stay(env, envs_idx):
        return torch.zeros_like(envs_idx, dtype=torch.bool)

    env, fn = terrain_env(
        make_managed_env,
        levels=[0, 1, 0, 1, 1],
        promote=stay,
        demote=None,
        start_level=1,
    )
    seen = set()
    for _ in range(30):
        end_episodes(env, 0.0)
        seen |= set(fn.subterrain().tolist())
    assert seen == {1, 3, 4}


def test_start_level_must_be_a_level(make_managed_env):
    with pytest.raises(ValueError, match="start_level"):
        terrain_env(make_managed_env, start_level=3)


def test_the_levels_come_from_the_layout_in_order(make_managed_env):
    """Level numbers needn't be consecutive, and several subterrains can share one."""
    env, fn = terrain_env(make_managed_env, levels=[6, 1, 3, 3])
    assert fn.level.tolist() == [1, 1, 1, 1]
    assert fn.subterrain().tolist() == [1, 1, 1, 1]

    end_episodes(env, 0.9, envs=[0, 1])
    assert fn.level.tolist() == [3, 3, 1, 1]
    assert set(fn.subterrain()[:2].tolist()) <= {2, 3}

    end_episodes(env, 0.9, envs=[0])
    assert fn.level.tolist() == [6, 3, 1, 1]
    assert fn.subterrain()[0] == 0
    assert fn.logging_values()["level_max"] == 6


def test_start_level_is_a_level_number_from_the_layout(make_managed_env):
    env, fn = terrain_env(make_managed_env, levels=[2, 5, 9], start_level=5)
    assert fn.level.tolist() == [5, 5, 5, 5]
    assert fn.subterrain().tolist() == [1, 1, 1, 1]


def test_a_layout_with_one_level_is_an_error(make_managed_env):
    with pytest.raises(ValueError, match="Every subterrain is on level 0"):
        terrain_env(make_managed_env, levels=[0, 0, 0])


def test_a_terrain_without_a_layout_is_an_error(make_managed_env):
    with pytest.raises(ValueError, match="needs a terrain from a TerrainLayout"):
        terrain_env(make_managed_env, levels=None)


def test_levels_survive_a_param_change(make_managed_env):
    env, fn = terrain_env(make_managed_env, start_level=1)
    end_episodes(env, 0.9, envs=[0])
    fn.demote_terminated = False
    assert fn.level.tolist() == [2, 1, 1, 1]


@dataclass(kw_only=True, eq=False)
class recording_condition(MdpFn):
    def __call__(self, env, envs_idx):
        return torch.zeros_like(envs_idx, dtype=torch.bool)

    def reset(self, envs_idx):
        self.last_reset = envs_idx.tolist()


def test_terrain_level_resets_its_conditions(make_managed_env):
    """So a condition can keep a value for each episode, and clear it for the next one."""
    promote = recording_condition()
    env, _ = terrain_env(make_managed_env, promote=promote)
    end_episodes(env, 0.0, envs=[1, 3])
    assert promote.last_reset == [1, 3]


"""
reward_at_least and reward_below
"""


def test_a_reward_condition_reads_the_latest_episodes_to_end(make_managed_env):
    env = build_env(make_managed_env, lambda env: {})
    at_least = curriculum.reward_at_least(reward="tracking", threshold=0.5)
    below = curriculum.reward_below(reward="tracking", threshold=0.5)
    for condition in (at_least, below):
        condition.context(env)
        condition.safe_build()

    end_episodes(env, 0.6)
    assert at_least(env) and not below(env)
    end_episodes(env, 0.4)
    assert below(env) and not at_least(env)


def test_a_reward_condition_is_false_until_an_episode_ends(make_managed_env):
    runs = []
    env = build_env(
        make_managed_env,
        lambda env: {
            "low_reward": {
                "when": curriculum.reward_below(reward="tracking", threshold=0.5),
                "fn": lambda env: runs.append(env.iteration),
            }
        },
    )
    env.reset()
    env.reward_value[:] = 1.0
    step(env, 3)
    end_episodes(env, 1.0)
    assert runs == []

    end_episodes(env, 0.0)
    step(env)
    assert runs == [env.iteration]


def test_a_reward_condition_given_envs_idx_grades_each_episode(make_managed_env):
    env = build_env(make_managed_env, lambda env: {})
    condition = curriculum.reward_at_least(reward="tracking", threshold=0.5)
    condition.context(env)
    condition.safe_build()

    env.reward_value[:] = torch.tensor([0.2, 0.5, 0.7, 0.1])
    step(env)

    result = condition(env, envs_idx=torch.tensor([0, 1, 2]))
    assert result.tolist() == [False, True, True]


def test_a_custom_condition_only_compares_the_mean(make_managed_env):
    @dataclass(kw_only=True, eq=False)
    class reward_near_zero(curriculum.RewardConditionMdpFn):
        def __call__(self, env, envs_idx=None):
            return abs(self.get_mean(envs_idx)) <= self.threshold

    env = build_env(make_managed_env, lambda env: {})
    condition = reward_near_zero(reward="tracking", threshold=0.1)
    condition.context(env)
    condition.safe_build()

    assert not condition(env)  # No episode has ended, so there's no mean yet
    end_episodes(env, 0.05)
    assert condition(env)
    end_episodes(env, 0.5)
    assert not condition(env)


def test_a_reward_condition_can_compare_after_the_weight(make_managed_env):
    env = build_env(make_managed_env, lambda env: {})
    condition = curriculum.reward_below(
        reward="penalty", threshold=0.0, before_weight=False
    )
    condition.context(env)
    condition.safe_build()
    end_episodes(env, 0.0)
    assert condition(env)


"""
Resuming from a checkpoint
"""


def saved_and_loaded(env, tmp_path):
    """The curriculum's state, as it comes back from a checkpoint."""
    path = tmp_path / "model.pt"
    torch.save(env.curriculum_manager.state_dict(), path)
    # The studio's export reads checkpoints this way, which only allows plain values
    return torch.load(path, weights_only=True)


def test_an_increment_carries_on_from_where_it_was(make_managed_env, tmp_path):
    def cfg(env):
        fn = curriculum.reward_weight(reward="tracking", increment=0.5)
        return {"weight": {"fn": fn}}

    env = build_env(make_managed_env, cfg)
    step(env, 4)
    weight = env.reward_manager.cfg["tracking"].weight

    resumed = build_env(make_managed_env, cfg)
    resumed.iteration = env.iteration + 1
    resumed.curriculum_manager.load_state_dict(saved_and_loaded(env, tmp_path))
    assert resumed.reward_manager.cfg["tracking"].weight == weight
    step(resumed)
    step(env)
    assert (
        resumed.reward_manager.cfg["tracking"].weight
        == env.reward_manager.cfg["tracking"].weight
    )


def test_a_fixed_value_isnt_set_again_after_a_resume(make_managed_env, tmp_path):
    def cfg(env):
        return {
            "fixed": {
                "fn": curriculum.reward_weight(reward="penalty", iterations={1: -1.0})
            }
        }

    env = build_env(make_managed_env, cfg)
    step(env, 3)
    # Something else has changed it since
    env.reward_manager.cfg["penalty"].weight = -2.0

    resumed = build_env(make_managed_env, cfg)
    resumed.iteration = env.iteration + 1
    resumed.curriculum_manager.load_state_dict(saved_and_loaded(env, tmp_path))
    step(resumed, 2)
    assert resumed.reward_manager.cfg["penalty"].weight == -2.0


def test_a_range_carries_on_from_where_it_was(make_managed_env, tmp_path):
    def cfg(env):
        fn = curriculum.command_range(
            command=env.command, increment={"x": 0.1}, limit={"x": 1.0}
        )
        return {"speed": {"fn": fn}}

    def add_command(env):
        env.command = CommandManager(env, range={"x": (-0.5, 0.5), "y": (0.0, 1.0)})

    env = build_env(make_managed_env, cfg, before=add_command)
    step(env, 3)
    resumed = build_env(make_managed_env, cfg, before=add_command)
    resumed.curriculum_manager.load_state_dict(saved_and_loaded(env, tmp_path))
    assert resumed.command.range == env.command.range
    assert env.command.range["x"] != (-0.5, 0.5)


def env_with_param(make_managed_env, start, **change):
    """An env whose curriculum changes the threshold of a function, and that function."""
    fn = counting_fn(threshold=start)
    env = build_env(
        make_managed_env,
        lambda env: {
            "param": {"fn": curriculum.fn_param(target=fn, param="threshold", **change)}
        },
        rewards={"counted": {"weight": 1.0, "fn": fn}},
    )
    return env, fn


@pytest.mark.parametrize("start", [0.3, (0.2, 0.4)])
def test_a_functions_param_carries_on_from_where_it_was(
    make_managed_env, tmp_path, start
):
    env, fn = env_with_param(make_managed_env, start, increment=0.1)
    step(env, 3)
    resumed, resumed_fn = env_with_param(make_managed_env, start, increment=0.1)
    resumed.curriculum_manager.load_state_dict(saved_and_loaded(env, tmp_path))
    assert resumed_fn.threshold == fn.threshold
    assert fn.threshold != start


def test_a_param_that_a_checkpoint_cant_hold_isnt_saved(make_managed_env, tmp_path):
    env, fn = env_with_param(make_managed_env, "low", iterations={1: "high"})
    step(env, 3)
    assert fn.threshold == "high"
    assert saved_and_loaded(env, tmp_path) == {}


def test_terrain_levels_carry_on_from_where_they_were(make_managed_env, tmp_path):
    env, fn = terrain_env(make_managed_env, start_level=1)
    end_episodes(env, [0.9, 0.6, 0.3, 0.9], envs=[0, 1, 2])

    resumed, resumed_fn = terrain_env(make_managed_env, start_level=1)
    resumed.curriculum_manager.load_state_dict(saved_and_loaded(env, tmp_path))
    resumed.reset()
    assert resumed_fn.level.tolist() == [2, 1, 0, 1]
    assert resumed_fn.subterrain().tolist() == [2, 1, 0, 1]


def test_terrain_levels_for_other_environments_are_left_out(make_managed_env):
    env, fn = terrain_env(make_managed_env, start_level=1)
    fn.load_state_dict({"level_idx": torch.tensor([2, 2])})
    assert fn.level.tolist() == [1, 1, 1, 1]
