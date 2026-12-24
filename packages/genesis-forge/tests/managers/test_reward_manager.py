"""
Behavior of RewardManager: weighted aggregation, episode logging, and dict-like access.

Uses a FakeEnv and plain/MdpFn reward functions -- no Genesis scene is built. Tests
call through the manager's real `build()`/`step()`/`reset()`, not a hand-replicated
dispatch, so they'd catch a change to how the manager calls a config item's function.
"""

from dataclasses import dataclass

import pytest
import torch

from genesis_forge.managers import RewardManager
from genesis_forge.managers.config import MdpFn


def echo_reward(env, value=1.0):
    return torch.full((env.num_envs,), value)


"""
step() -- weighted aggregation
"""


def test_step_sums_weighted_dt_scaled_values(env):
    mgr = RewardManager(
        env,
        cfg={
            "a": {"fn": echo_reward, "params": {"value": 2.0}, "weight": 3.0},
            "b": {"fn": echo_reward, "params": {"value": 1.0}, "weight": -1.0},
        },
    )
    mgr.build()

    result = mgr.step()

    # (2.0 * 3.0 + 1.0 * -1.0) * dt = 5.0 * dt
    expected = torch.full((env.num_envs,), 5.0 * env.dt)
    assert torch.allclose(result, expected)
    assert torch.equal(mgr.rewards, result)


def test_step_executes_zero_weight_functions_but_discards_their_value(env):
    """Stateful functions (velocity histories, previous distances) must stay current
    while a curriculum parks a term at weight 0, so the function still runs every
    step -- only its value is discarded."""
    calls = []

    def spy(env):
        calls.append(1)
        return torch.full((env.num_envs,), 100.0)

    mgr = RewardManager(env, cfg={"parked": {"fn": spy, "weight": 0.0}})
    mgr.build()
    result = mgr.step()

    assert calls == [1]
    assert torch.equal(result, torch.zeros(env.num_envs))


def test_step_returns_the_unchanged_buffer_when_disabled(env):
    mgr = RewardManager(env, cfg={"a": {"fn": echo_reward, "weight": 1.0}})
    mgr.build()
    first = mgr.step().clone()
    mgr.enabled = False

    result = mgr.step()

    assert torch.equal(result, first)


"""
step() -- episode data accumulation for logging
"""


def test_step_accumulates_episode_data_when_logging_enabled(env):
    mgr = RewardManager(
        env,
        cfg={"a": {"fn": echo_reward, "params": {"value": 2.0}, "weight": 3.0}},
        logging_enabled=True,
    )
    mgr.build()
    mgr.step()
    mgr.step()

    expected = torch.full((env.num_envs,), 2 * (2.0 * 3.0 * env.dt))
    assert torch.allclose(mgr.episode_data["a"], expected)


def test_step_accumulates_episode_data_when_logging_disabled(env):
    """Logging only controls what's written to the extras, so the means stay known."""
    mgr = RewardManager(
        env, cfg={"a": {"fn": echo_reward, "weight": 1.0}}, logging_enabled=False
    )
    mgr.build()
    mgr.step()

    assert torch.allclose(mgr.episode_data["a"], torch.full((env.num_envs,), env.dt))


"""
reset() -- episode mean logging
"""


def test_reset_logs_the_mean_reward_before_and_after_weight(env):
    mgr = RewardManager(
        env, cfg={"a": {"fn": echo_reward, "params": {"value": 2.0}, "weight": 3.0}}
    )
    mgr.build()
    mgr.step()  # one step: episode_data = 2.0 * 3.0 * dt, episode_seconds = dt

    mgr.reset()

    assert mgr.last_episode_mean_reward("a", before_weight=False) == pytest.approx(6.0)
    assert mgr.last_episode_mean_reward("a", before_weight=True) == pytest.approx(2.0)


def test_a_reset_before_the_first_step_gives_a_zero_mean_not_nan(env):
    """The episode clock starts nearly at zero, so an early reset doesn't divide 0 by 0."""
    mgr = RewardManager(env, cfg={"a": {"fn": echo_reward, "weight": 1.0}})
    mgr.build()

    mgr.reset()

    assert mgr.last_episode_mean_reward("a") == 0.0


def test_last_episode_mean_reward_defaults_to_zero_before_any_reset(env):
    mgr = RewardManager(env, cfg={"a": {"fn": echo_reward, "weight": 2.0}})
    mgr.build()

    assert mgr.last_episode_mean_reward("a") == 0.0


def test_there_is_no_episode_mean_until_an_episode_ends(env):
    mgr = RewardManager(
        env, cfg={"a": {"weight": 1.0, "fn": lambda env: echo_reward(env, 0.0)}}
    )
    mgr.build()
    mgr.reset()  # The reset before the first step
    assert not mgr.has_last_episode_mean("a")
    mgr.step()
    assert not mgr.has_last_episode_mean("a")
    mgr.reset([0])
    assert mgr.has_last_episode_mean("a")  # Even though the mean is 0


def test_a_gated_reward_has_no_episode_mean_until_it_was_active_in_one(env):
    active = torch.zeros(env.num_envs, dtype=torch.bool)
    mgr = RewardManager(
        env, cfg={"a": {"weight": 1.0, "fn": echo_reward, "when": lambda env: active}}
    )
    mgr.build()
    mgr.step()
    mgr.reset()
    assert not mgr.has_last_episode_mean("a")

    active[:] = True
    mgr.step()
    mgr.reset()
    assert mgr.has_last_episode_mean("a")

    active[:] = False
    mgr.step()
    mgr.reset()
    assert mgr.has_last_episode_mean("a")  # The previous mean is kept


def test_episode_mean_reward_for_envs_is_per_env_and_per_second(env):
    """Each env gets its own mean, before and after weight, for the episode so far."""

    def by_env(env):
        return torch.arange(env.num_envs, dtype=torch.float32)

    mgr = RewardManager(env, cfg={"a": {"fn": by_env, "weight": 2.0}})
    mgr.build()
    mgr.step()
    mgr.step()

    before = mgr.episode_mean_reward_for_envs("a", torch.tensor([1, 3]))
    after = mgr.episode_mean_reward_for_envs(
        "a", torch.tensor([1, 3]), before_weight=False
    )
    assert torch.allclose(before, torch.tensor([1.0, 3.0]))
    assert torch.allclose(after, torch.tensor([2.0, 6.0]))
    assert torch.allclose(
        mgr.episode_mean_reward_for_envs("a"), torch.arange(env.num_envs).float()
    )


def test_episode_means_are_known_at_zero_weight(env):
    """A reward parked at weight 0 still has a mean before its weight."""
    mgr = RewardManager(
        env, cfg={"a": {"fn": echo_reward, "params": {"value": 2.0}, "weight": 0.0}}
    )
    mgr.build()
    mgr.step()

    assert torch.allclose(
        mgr.episode_mean_reward_for_envs("a"), torch.full((env.num_envs,), 2.0)
    )
    mgr.reset()
    assert mgr.last_episode_mean_reward("a") == pytest.approx(2.0)


def test_a_weight_change_mid_episode_does_not_skew_the_mean(env):
    """The mean before weight is the same whatever the weight was along the way."""
    mgr = RewardManager(
        env, cfg={"a": {"fn": echo_reward, "params": {"value": 2.0}, "weight": 1.0}}
    )
    mgr.build()
    mgr.step()
    mgr["a"].weight = 5.0
    mgr.step()

    assert torch.allclose(
        mgr.episode_mean_reward_for_envs("a"), torch.full((env.num_envs,), 2.0)
    )


def test_reset_records_the_mean_but_does_not_log_when_logging_disabled(env):
    mgr = RewardManager(
        env,
        cfg={"a": {"fn": echo_reward, "params": {"value": 2.0}, "weight": 3.0}},
        logging_enabled=False,
    )
    mgr.build()
    mgr.step()

    mgr.reset()

    assert mgr.last_episode_mean_reward("a") == pytest.approx(2.0)
    assert "Rewards / a" not in env.extras[env.extras_logging_key]


def test_reset_writes_to_the_env_extras_logging_dict(env):
    mgr = RewardManager(env, cfg={"a": {"fn": echo_reward, "weight": 2.0}})
    mgr.build()
    mgr.step()

    mgr.reset()

    logging_dict = env.extras[env.extras_logging_key]
    assert "Rewards / a" in logging_dict


def test_reset_skips_logging_zero_weight_items(env):
    mgr = RewardManager(env, cfg={"a": {"fn": echo_reward, "weight": 0.0}})
    mgr.build()
    mgr.step()

    mgr.reset()

    logging_dict = env.extras[env.extras_logging_key]
    assert "Rewards / a" not in logging_dict


def test_reset_without_indices_resets_every_env(env):
    mgr = RewardManager(env, cfg={"a": {"fn": echo_reward, "weight": 1.0}})
    mgr.build()
    mgr.step()

    mgr.reset()

    assert torch.equal(mgr.episode_data["a"], torch.zeros(env.num_envs))


def test_reset_only_clears_the_given_envs_idx(env):
    mgr = RewardManager(env, cfg={"a": {"fn": echo_reward, "weight": 1.0}})
    mgr.build()
    mgr.step()

    mgr.reset(torch.tensor([0]))

    assert mgr.episode_data["a"][0] == 0.0
    assert torch.all(mgr.episode_data["a"][1:] != 0.0)


"""
reset() -- forwards to stateful reward functions
"""


def test_reset_forwards_to_the_config_items_reset(env):
    @dataclass(kw_only=True, eq=False)
    class Stateful(MdpFn):
        def build(self):
            self.has_reset = torch.zeros(self.env.num_envs)

        def reset(self, envs_idx):
            self.has_reset[envs_idx] = 1.0

        def __call__(self, env):
            return torch.zeros(env.num_envs)

    fn = Stateful()
    mgr = RewardManager(env, cfg={"a": {"fn": fn, "weight": 1.0}})
    mgr.build()

    mgr.reset(torch.tensor([0, 2]))

    assert torch.equal(fn.has_reset, torch.tensor([1.0, 0.0, 1.0, 0.0]))


"""
build() -- builds each config item's function
"""


def test_build_builds_each_mdp_fn_config_item(env):
    @dataclass(kw_only=True, eq=False)
    class Counting(MdpFn):
        def build(self):
            self.builds = getattr(self, "builds", 0) + 1

        def __call__(self, env):
            return torch.zeros(env.num_envs)

    fn = Counting()
    mgr = RewardManager(env, cfg={"a": {"fn": fn, "weight": 1.0}})
    assert getattr(fn, "builds", 0) == 0

    mgr.build()

    assert fn.builds == 1


"""
when -- gated rewards
"""


def toggle(mask: torch.Tensor):
    """A `when` condition that reads `mask` each step, so a test can flip it in place."""
    return lambda env: mask


def test_gated_off_envs_add_no_reward(env):
    mask = torch.tensor([True, False, True, False])
    mgr = RewardManager(
        env,
        cfg={
            "a": {
                "fn": echo_reward,
                "params": {"value": 2.0},
                "weight": 3.0,
                "when": toggle(mask),
            }
        },
    )
    mgr.build()

    result = mgr.step()

    expected = torch.tensor([6.0, 0.0, 6.0, 0.0]) * env.dt
    assert torch.allclose(result, expected)


def test_gated_off_envs_drop_a_non_finite_value(env):
    mask = torch.tensor([True, False, True, False])
    mgr = RewardManager(
        env,
        cfg={
            "a": {
                "fn": lambda env: torch.tensor([1.0, float("nan"), 1.0, float("inf")]),
                "weight": 1.0,
                "when": toggle(mask),
            }
        },
    )
    mgr.build()

    result = mgr.step()

    assert torch.isfinite(result).all()
    assert torch.allclose(result, torch.tensor([1.0, 0.0, 1.0, 0.0]) * env.dt)


def test_gated_function_runs_while_every_env_is_off(env):
    calls = []

    def spy(env):
        calls.append(1)
        return torch.ones(env.num_envs)

    mask = torch.zeros(env.num_envs, dtype=torch.bool)
    mgr = RewardManager(
        env, cfg={"a": {"fn": spy, "weight": 1.0, "when": toggle(mask)}}
    )
    mgr.build()
    mgr.step()

    assert calls == [1]


def test_gated_mean_is_per_active_second(env):
    """Covers AE2: active for half the episode, the mean is not halved."""
    mask = torch.ones(env.num_envs, dtype=torch.bool)
    mgr = RewardManager(
        env,
        cfg={
            "a": {
                "fn": echo_reward,
                "params": {"value": 2.0},
                "weight": 1.0,
                "when": toggle(mask),
            }
        },
    )
    mgr.build()

    mgr.step()
    mask[:] = False
    mgr.step()

    assert torch.allclose(
        mgr.episode_mean_reward_for_envs("a"), torch.full((env.num_envs,), 2.0)
    )
    mgr.reset()
    assert mgr.last_episode_mean_reward("a") == pytest.approx(2.0)


def test_gated_mean_is_zero_for_an_env_never_active(env):
    mask = torch.tensor([True, False, True, False])
    mgr = RewardManager(
        env,
        cfg={
            "a": {
                "fn": echo_reward,
                "params": {"value": 2.0},
                "weight": 1.0,
                "when": toggle(mask),
            }
        },
    )
    mgr.build()
    mgr.step()

    assert torch.allclose(
        mgr.episode_mean_reward_for_envs("a"), torch.tensor([2.0, 0.0, 2.0, 0.0])
    )


def test_gated_logged_mean_skips_envs_never_active(env):
    """Covers AE3: four envs reset together, two never active."""
    mask = torch.tensor([True, False, True, False])
    mgr = RewardManager(
        env,
        cfg={
            "a": {
                "fn": echo_reward,
                "params": {"value": 2.0},
                "weight": 1.5,
                "when": toggle(mask),
            }
        },
    )
    mgr.build()
    mgr.step()
    mgr.reset()

    assert mgr.last_episode_mean_reward("a") == pytest.approx(2.0)
    logged = env.extras[env.extras_logging_key]["Rewards / a"]
    assert float(logged) == pytest.approx(3.0)


def test_gated_logged_mean_is_kept_when_no_reset_env_was_active(env):
    mask = torch.ones(env.num_envs, dtype=torch.bool)
    mgr = RewardManager(
        env,
        cfg={
            "a": {
                "fn": echo_reward,
                "params": {"value": 2.0},
                "weight": 1.0,
                "when": toggle(mask),
            }
        },
    )
    mgr.build()
    mgr.step()
    mgr.reset()
    assert mgr.last_episode_mean_reward("a") == pytest.approx(2.0)

    mask[:] = False
    mgr.step()
    mgr.reset()

    assert mgr.last_episode_mean_reward("a") == pytest.approx(2.0)


def test_gated_reward_logs_its_active_share(env):
    """Active for half of env 0's episode and none of the others': 1/8 on average."""
    mask = torch.tensor([True, False, False, False])
    mgr = RewardManager(
        env,
        cfg={"a": {"fn": echo_reward, "weight": 1.0, "when": lambda e: mask}},
    )
    mgr.build()
    mgr.step()
    mask[0] = False
    mgr.step()
    mgr.reset()

    logged = env.extras[env.extras_logging_key]
    assert float(logged["Rewards Active / a"]) == pytest.approx(0.125)


def test_ungated_reward_logs_no_active_share(env):
    mgr = RewardManager(env, cfg={"a": {"fn": echo_reward, "weight": 1.0}})
    mgr.build()
    mgr.step()
    mgr.reset()

    assert "Rewards Active / a" not in env.extras[env.extras_logging_key]


def test_reset_clears_active_time_for_reset_envs_only(env):
    mask = torch.ones(env.num_envs, dtype=torch.bool)
    mgr = RewardManager(
        env,
        cfg={
            "a": {
                "fn": echo_reward,
                "params": {"value": 2.0},
                "weight": 1.0,
                "when": toggle(mask),
            }
        },
    )
    mgr.build()
    mgr.step()
    mgr.reset(torch.tensor([0, 1]))

    # Envs 0 and 1 start over with no active time; envs 2 and 3 keep theirs
    assert torch.allclose(
        mgr.episode_mean_reward_for_envs("a"), torch.tensor([0.0, 0.0, 2.0, 2.0])
    )


"""
Dict-like access
"""


def test_dict_like_access(env):
    mgr = RewardManager(env, cfg={"a": {"fn": echo_reward, "weight": 1.0}})

    assert "a" in mgr
    assert len(mgr) == 1
    assert list(mgr) == ["a"]
    assert mgr["a"].weight == 1.0

    mgr["b"] = mgr["a"]
    assert len(mgr) == 2
    assert "b" in mgr

    del mgr["a"]
    assert "a" not in mgr
    assert len(mgr) == 1
