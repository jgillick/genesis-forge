"""
Behavior of CurriculumManager: when global and per-env items run, how ``when`` and
``cooldown_iterations`` gate them, the scope rules between items and conditions, and
that its changes reach the config items the other managers actually read.

Runs a real ManagedEnvironment over an empty scene (the ``make_managed_env`` fixture), so
the iteration clock, the reward means and the reset order are the ones training uses.
"""

from dataclasses import dataclass

import pytest
import torch

from genesis_forge.managers import (
    CurriculumManager,
    CurriculumMdpFn,
    MdpFn,
    RewardManager,
    TerminationManager,
)
from genesis_forge.mdp import curriculum


def build_env(
    make_managed_env,
    curriculum_cfg,
    steps_per_iteration=1,
    rewards=None,
    enabled=True,
):
    """
    An env with a "tracking" reward that reads ``env.reward_value``, a "penalty" reward of
    1.0 at weight -0.1, and a termination that ends the episodes where ``env.done`` is set.
    """

    def configure(env):
        env.reward_value = torch.zeros(env.num_envs)
        env.done = torch.zeros(env.num_envs, dtype=torch.bool)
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
            env, term_cfg={"done": {"fn": lambda env: env.done}}
        )
        env.curriculum_manager = CurriculumManager(
            env, cfg=curriculum_cfg(env), enabled=enabled
        )

    env = make_managed_env(configure)
    env.steps_per_iteration = steps_per_iteration
    return env


def step(env, times=1):
    for _ in range(times):
        env.step(torch.zeros(env.num_envs, 0))


def run_to(env, iteration):
    """Step until the most recent step is the first of ``iteration``."""
    while env.step_count == 0 or env.iteration < iteration:
        step(env)


def end_episodes(env, reward_value, envs=None):
    """Play one step with this reward, and end the episodes of ``envs`` (all by default)."""
    env.reward_value[:] = torch.as_tensor(reward_value)
    env.done[:] = False
    env.done[envs if envs is not None else slice(None)] = True
    step(env)
    env.done[:] = False


"""
Global items: once per iteration
"""


def test_stage_table_is_in_place_from_the_build(make_managed_env):
    env = build_env(
        make_managed_env,
        lambda env: {
            "penalty": {
                "fn": curriculum.reward_weight(
                    reward="penalty", iterations={0: -0.5, 10: -1.0}
                )
            }
        },
    )
    assert env.reward_manager["penalty"].weight == -0.5


def test_stage_table_is_a_step_function_on_the_iteration(make_managed_env):
    env = build_env(
        make_managed_env,
        lambda env: {
            "penalty": {
                "fn": curriculum.reward_weight(
                    reward="penalty", iterations={0: -0.1, 2: -0.5, 4: -1.0}
                )
            }
        },
        steps_per_iteration=3,
    )
    weights = {}
    for _ in range(18):
        step(env)
        weights[env.iteration] = env.reward_manager["penalty"].weight
    assert weights == {0: -0.1, 1: -0.1, 2: -0.5, 3: -0.5, 4: -1.0, 5: -1.0}


def test_global_items_run_once_per_iteration(make_managed_env):
    calls = []
    env = build_env(
        make_managed_env,
        lambda env: {"spy": {"fn": lambda env: calls.append(env.iteration)}},
        steps_per_iteration=4,
    )
    calls.clear()  # The call at the build

    step(env, 12)

    assert calls == [1, 2]


def test_warns_when_the_iteration_clock_counts_steps(make_managed_env):
    env = build_env(
        make_managed_env,
        lambda env: {"spy": {"fn": lambda env: None}},
        steps_per_iteration=None,
    )
    with pytest.warns(UserWarning, match="steps_per_iteration"):
        step(env, 2)


def test_per_env_items_dont_need_the_iteration_clock(make_managed_env, recwarn):
    env = build_env(
        make_managed_env,
        lambda env: {"spy": {"fn": lambda env, envs_idx: None}},
        steps_per_iteration=None,
    )
    step(env, 2)
    assert not [w for w in recwarn if "steps_per_iteration" in str(w.message)]


"""
Global items: when and cooldown_iterations
"""


def ramp_cfg(cooldown=0):
    def cfg(env):
        item = {
            "fn": curriculum.reward_weight(
                reward="penalty", increment=-0.1, limit=-0.35
            ),
            "when": curriculum.reward_at_least(reward="tracking", threshold=0.5),
        }
        if cooldown:
            item["cooldown_iterations"] = cooldown
        return {"penalty": item}

    return cfg


def test_a_gated_item_waits_for_its_condition(make_managed_env):
    env = build_env(make_managed_env, ramp_cfg())
    # Each of these is a one-step episode, so its mean is that step's reward
    for _ in range(3):
        end_episodes(env, 0.2)
    assert env.reward_manager["penalty"].weight == pytest.approx(-0.1)

    end_episodes(env, 0.9)
    step(env)
    assert env.reward_manager["penalty"].weight == pytest.approx(-0.2)


def test_a_gated_item_rests_for_its_cooldown_after_it_runs(make_managed_env):
    env = build_env(make_managed_env, ramp_cfg(cooldown=2))
    end_episodes(env, 0.9)  # iteration 0
    weights = []
    for _ in range(5):  # iterations 1 to 5
        step(env)
        weights.append(round(env.reward_manager["penalty"].weight, 3))
    # Runs at 1, rests at 2, runs at 3, rests at 4, and stops at its limit at 5
    assert weights == [-0.2, -0.2, -0.3, -0.3, -0.35]


def test_a_global_condition_must_return_one_bool(make_managed_env):
    env = build_env(
        make_managed_env,
        lambda env: {
            "penalty": {
                "fn": curriculum.reward_weight(reward="penalty", increment=-0.1),
                "when": lambda env: torch.ones(env.num_envs, dtype=torch.bool),
            }
        },
    )
    with pytest.raises(TypeError, match="must return one bool"):
        step(env, 2)


"""
Scope rules
"""


def test_a_global_item_cannot_have_a_per_env_condition(make_managed_env):
    with pytest.raises(ValueError, match="must be global too"):
        build_env(
            make_managed_env,
            lambda env: {
                "penalty": {
                    "fn": curriculum.reward_weight(reward="penalty", increment=-0.1),
                    "when": curriculum.reward_at_least(
                        reward="tracking", threshold=0.5, per_env=True
                    ),
                }
            },
        )


def test_a_plain_function_with_envs_idx_is_a_per_env_condition(make_managed_env):
    with pytest.raises(ValueError, match="must be global too"):
        build_env(
            make_managed_env,
            lambda env: {
                "spy": {
                    "fn": lambda env: None,
                    "when": lambda env, envs_idx: torch.ones_like(envs_idx).bool(),
                }
            },
        )


def test_cooldown_needs_a_condition(make_managed_env):
    with pytest.raises(ValueError, match="no 'when'"):
        build_env(
            make_managed_env,
            lambda env: {"spy": {"fn": lambda env: None, "cooldown_iterations": 2}},
        )


@dataclass(kw_only=True, eq=False)
class global_change(CurriculumMdpFn):
    def __call__(self, env):
        env.global_calls = getattr(env, "global_calls", 0) + 1


@dataclass(kw_only=True, eq=False)
class per_env_change(CurriculumMdpFn):
    def __call__(self, env, envs_idx):
        env.changed = envs_idx.tolist()


def test_the_arguments_of_a_curriculum_function_decide_when_it_runs(make_managed_env):
    env = build_env(
        make_managed_env,
        lambda env: {"all": {"fn": global_change()}, "each": {"fn": per_env_change()}},
        steps_per_iteration=100,
    )
    end_episodes(env, 0.5, envs=[1, 3])
    assert env.changed == [1, 3]
    # Only at the build, since the next iteration hasn't started
    assert env.global_calls == 1


def test_cooldown_does_not_apply_to_a_per_env_item(make_managed_env):
    with pytest.raises(ValueError, match="per-env"):
        build_env(
            make_managed_env,
            lambda env: {
                "spy": {
                    "fn": lambda env, envs_idx: None,
                    "when": lambda env: True,
                    "cooldown_iterations": 2,
                }
            },
        )


"""
Per-env items: as episodes end
"""


def grading_cfg(graded, when=None):
    """A per-env item that records which episodes it graded, and their tracking means."""

    def grade(env, envs_idx):
        means = env.reward_manager.episode_mean_reward_for_envs("tracking", envs_idx)
        graded.append((envs_idx.tolist(), [round(m, 3) for m in means.tolist()]))

    def cfg(env):
        item = {"fn": grade}
        if when is not None:
            item["when"] = when
        return {"grade": item}

    return cfg


def test_per_env_items_grade_episodes_before_their_data_is_cleared(make_managed_env):
    graded = []
    env = build_env(make_managed_env, grading_cfg(graded))
    assert graded == []  # The first reset has no episode to grade

    end_episodes(env, [0.2, 0.4, 0.6, 0.8], envs=[0, 2])

    assert graded == [([0, 2], [0.2, 0.6])]


def test_a_per_env_condition_picks_the_environments(make_managed_env):
    graded = []
    env = build_env(
        make_managed_env,
        grading_cfg(
            graded,
            when=curriculum.reward_at_least(
                reward="tracking", threshold=0.5, per_env=True
            ),
        ),
    )
    end_episodes(env, [0.2, 0.4, 0.6, 0.8], envs=[0, 2])
    assert graded == [([2], [0.6])]


def test_a_global_condition_gates_a_per_env_item_from_its_first_check(
    make_managed_env,
):
    graded = []
    env = build_env(make_managed_env, grading_cfg(graded, when=lambda env: env.open))
    env.open = True

    # Iteration 0 hasn't been checked, so the gate is still closed
    end_episodes(env, 0.5)
    assert graded == []

    end_episodes(env, 0.5)
    assert len(graded) == 1

    env.open = False
    step(env)
    end_episodes(env, 0.5)
    assert len(graded) == 1


def test_a_per_env_condition_must_return_one_bool_per_env(make_managed_env):
    env = build_env(
        make_managed_env,
        grading_cfg([], when=lambda env, envs_idx: torch.tensor(True)),
    )
    with pytest.raises(TypeError, match="one value for each of"):
        end_episodes(env, 0.5)


"""
Enabled and logging
"""


def test_a_disabled_manager_changes_nothing(make_managed_env):
    graded = []

    def cfg(env):
        return {
            **grading_cfg(graded)(env),
            "penalty": {
                "fn": curriculum.reward_weight(
                    reward="penalty", iterations={0: -0.4, 2: -1.0}
                )
            },
        }

    env = build_env(make_managed_env, cfg, enabled=False)
    run_to(env, 3)
    end_episodes(env, 0.5)

    assert env.reward_manager["penalty"].weight == -0.1
    assert graded == []


def test_logs_the_values_it_sets_when_episodes_end(make_managed_env):
    env = build_env(
        make_managed_env,
        lambda env: {
            "penalty": {
                "fn": curriculum.reward_weight(reward="penalty", iterations={0: -0.4})
            }
        },
    )
    end_episodes(env, 0.5)
    assert env.extras["episode"]["Curriculum / penalty / weight"] == -0.4


"""
Live config: the mjlab deep-copy footgun

mjlab deep-copies its manager configs at init, so a curriculum that writes to the config
changes a copy nobody reads. These lock in that Genesis Forge's curriculum changes the
objects the other managers use.
"""


@dataclass(kw_only=True, eq=False)
class scaled_reward(MdpFn):
    scale: float = 1.0

    def build(self):
        self.builds = getattr(self, "builds", 0) + 1

    def __call__(self, env):
        return torch.full((env.num_envs,), self.scale)


def test_a_param_change_reaches_the_function_the_reward_manager_calls(
    make_managed_env,
):
    fn = scaled_reward(scale=1.0)
    env = build_env(
        make_managed_env,
        lambda env: {
            "scale": {
                "fn": curriculum.fn_param(
                    target=fn, param="scale", iterations={2: 3.0}
                ),
            }
        },
        rewards={"scaled": {"weight": 1.0, "fn": fn}},
    )
    assert env.reward_manager["scaled"].fn is fn
    builds = fn.builds

    run_to(env, 2)

    assert fn.scale == 3.0
    assert fn.builds == builds + 1
    # The scaled reward is now 3.0, beside the penalty of 1.0 * -0.1
    rewards = env.reward_manager.step()
    assert torch.allclose(rewards, torch.full((4,), (3.0 - 0.1) * env.dt))


def test_a_weight_change_reaches_the_rewards_the_manager_returns(make_managed_env):
    env = build_env(
        make_managed_env,
        lambda env: {
            "penalty": {
                "fn": curriculum.reward_weight(
                    reward="penalty", iterations={0: -0.1, 2: -2.0}
                )
            }
        },
    )
    run_to(env, 2)

    rewards = env.reward_manager.step()

    # The tracking reward is 0, so this is all the penalty: 1.0 * -2.0 * dt
    assert torch.allclose(rewards, torch.full((4,), -2.0 * env.dt))
