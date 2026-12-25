"""
Behavior of the maximum episode length: how a new length reaches the environments, with
and without random scaling.
"""

import torch

from genesis_forge.genesis_env import GenesisEnv


def make_env(length_sec=10, scaling=0.0, num_envs=4) -> GenesisEnv:
    return GenesisEnv(
        num_envs=num_envs,
        dt=0.1,
        max_episode_length_sec=length_sec,
        max_episode_random_scaling=scaling,
    )


def test_a_new_length_applies_to_each_env_when_it_resets():
    env = make_env()
    assert env.max_episode_length.tolist() == [100, 100, 100, 100]

    env.set_max_episode_length(20)
    env.reset([1, 3])

    assert env.max_episode_length.tolist() == [100, 200, 100, 200]


def test_random_scaling_is_applied_around_the_new_length():
    env = make_env(scaling=0.1, num_envs=256)
    env.set_max_episode_length(20)
    env.reset()

    assert torch.all(env.max_episode_length >= 180)
    assert torch.all(env.max_episode_length <= 220)
    assert env.max_episode_length.unique().numel() > 1


def test_a_length_can_be_set_on_an_env_created_without_one():
    env = make_env(length_sec=None)
    env.reset()
    assert env.max_episode_length is None

    env.set_max_episode_length(20)
    env.reset()

    assert env.max_episode_length.tolist() == [200, 200, 200, 200]
