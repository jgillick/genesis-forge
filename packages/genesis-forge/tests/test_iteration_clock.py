"""
Behavior of the training iteration clock, `GenesisEnv.iteration`: counted from the
step count and ``steps_per_iteration``, settable for a resumed run, and reachable through
the RL wrappers.
"""

import pytest
import torch

from genesis_forge.genesis_env import GenesisEnv
from genesis_forge.managed_env import ManagedEnvironment
from genesis_forge.wrappers.rsl_rl import RslRlWrapper
from genesis_forge.wrappers.skrl import SkrlEnvWrapper
from genesis_forge.wrappers.wrapper import Wrapper


def make_env() -> GenesisEnv:
    return GenesisEnv(num_envs=2, max_episode_length_sec=None)


def step(env, times=1):
    for _ in range(times):
        env.step(torch.zeros(2, 1))


def iterations_of_each_step(env, steps):
    seen = []
    for _ in range(steps):
        step(env)
        seen.append(env.iteration)
    return seen


def test_without_steps_per_iteration_it_counts_steps():
    env = make_env()
    assert env.iteration == 0
    assert iterations_of_each_step(env, 3) == [0, 1, 2]


def test_it_counts_iterations_of_steps_per_iteration():
    env = make_env()
    env.steps_per_iteration = 3
    assert iterations_of_each_step(env, 7) == [0, 0, 0, 1, 1, 1, 2]


def test_steps_per_iteration_can_be_set_when_the_env_is_created():
    env = GenesisEnv(num_envs=2, max_episode_length_sec=None, steps_per_iteration=3)
    assert env.steps_per_iteration == 3
    assert iterations_of_each_step(env, 4) == [0, 0, 0, 1]


def test_managed_environment_passes_steps_per_iteration_on():
    env = ManagedEnvironment(num_envs=2, steps_per_iteration=24)
    assert env.steps_per_iteration == 24


def test_steps_per_iteration_is_checked_when_the_env_is_created():
    with pytest.raises(ValueError, match="at least 1"):
        GenesisEnv(num_envs=2, steps_per_iteration=0)


def test_a_resumed_run_starts_at_the_iteration_it_is_given():
    env = make_env()
    env.steps_per_iteration = 3
    env.iteration = 100
    assert iterations_of_each_step(env, 4) == [100, 100, 100, 101]


def test_setting_it_between_iterations_sets_the_next_one():
    env = make_env()
    env.steps_per_iteration = 2
    step(env, 4)
    env.iteration = 10
    assert iterations_of_each_step(env, 3) == [10, 10, 11]


def test_changing_steps_per_iteration_keeps_the_count_going():
    env = make_env()
    step(env, 3)  # iterations 0, 1 and 2, a step each
    env.steps_per_iteration = 2
    assert iterations_of_each_step(env, 4) == [3, 3, 4, 4]


def test_steps_per_iteration_must_be_positive():
    with pytest.raises(ValueError, match="at least 1"):
        make_env().steps_per_iteration = 0


@pytest.mark.parametrize(
    "wrap",
    [Wrapper, RslRlWrapper, SkrlEnvWrapper, lambda env: RslRlWrapper(Wrapper(env))],
    ids=["Wrapper", "RslRlWrapper", "SkrlEnvWrapper", "nested"],
)
def test_wrappers_set_and_read_the_clock_of_the_env_they_wrap(wrap):
    env = make_env()
    wrapped = wrap(env)

    wrapped.steps_per_iteration = 4
    wrapped.iteration = 7

    assert env.steps_per_iteration == 4
    assert env.iteration == 7
    assert wrapped.iteration == 7
    assert "iteration" not in vars(wrapped)
    assert "steps_per_iteration" not in vars(wrapped)
