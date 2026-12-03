"""Behavior of DelayBuffer: fixed and randomized per-env latency, for actions and observations.

Uses plain tensors -- no manager, no Genesis scene.
"""

import pytest
import torch

from genesis_forge.managers import ActionDelayBuffer, DelayBuffer


def make_buffer(delay_step, num_envs=4, size=2):
    buf = DelayBuffer(delay_step)
    buf.build(num_envs=num_envs, size=size)
    return buf


def test_no_delay_returns_the_input_untouched():
    buf = make_buffer(0)
    actions = torch.full((4, 2), 0.1)
    assert not buf.enabled
    assert buf.range == (0, 0)
    assert buf.push(actions) is actions
    assert torch.equal(buf.delay_steps, torch.zeros(4, dtype=torch.long))
    buf.reset(torch.tensor([1]))  # must not raise


def test_fixed_delay_delivers_each_action_delay_steps_later():
    buf = make_buffer(2)
    assert buf.enabled
    assert torch.equal(buf.delay_steps, torch.full((4,), 2))

    a = torch.full((4, 2), 0.1)
    b = torch.full((4, 2), 0.2)
    # The first values repeat until there are 2 steps of history
    assert torch.equal(buf.push(a), a)
    assert torch.equal(buf.push(b), a)
    assert torch.equal(buf.push(torch.full((4, 2), 0.3)), a)
    assert torch.equal(buf.push(torch.full((4, 2), 0.4)), b)


def test_delayed_output_is_a_copy_of_the_pushed_actions():
    """Mutating the caller's tensor after a push doesn't change what is queued."""
    buf = make_buffer(1)
    actions = torch.full((4, 2), 0.1)
    buf.push(actions)
    actions.fill_(0.9)
    assert torch.equal(buf.push(torch.zeros((4, 2))), torch.full((4, 2), 0.1))


def test_range_draws_a_delay_per_env_within_the_range():
    torch.manual_seed(0)
    buf = make_buffer((1, 3), num_envs=64)

    assert buf.range == (1, 3)
    assert buf.delay_steps.shape == (64,)
    assert buf.delay_steps.min() >= 1
    assert buf.delay_steps.max() <= 3
    # With 64 draws from three values, a single repeated value means no randomization.
    assert len(torch.unique(buf.delay_steps)) > 1


def test_range_delivers_each_env_its_own_delayed_action():
    """Env i receives the action from `delay_steps[i]` steps ago, or the first one
    until there's that much history."""
    torch.manual_seed(0)
    num_envs = 16
    buf = make_buffer((0, 2), num_envs=num_envs)
    delays = buf.delay_steps.clone()

    # Step t pushes the value (t + 1) / 10 to every env, so the origin of what a push
    # returns is readable off its value.
    sent = []
    for t in range(4):
        actions = torch.full((num_envs, 2), (t + 1) / 10)
        sent.append(actions)
        delivered = buf.push(actions)

        expected = torch.zeros((num_envs, 2))
        for i in range(num_envs):
            origin = max(t - int(delays[i]), 0)
            expected[i] = sent[origin][i]
        assert torch.equal(delivered, expected), f"step {t}"


def test_reset_drops_queued_values_for_reset_envs_only():
    """A reset env starts over from its first new value, not the old episode's."""
    buf = make_buffer(1)
    queued = torch.full((4, 2), 0.1)
    buf.push(queued)
    buf.reset(torch.tensor([1]))

    expected = queued.clone()
    expected[1] = 0.2
    assert torch.equal(buf.push(torch.full((4, 2), 0.2)), expected)


def test_reset_redraws_delay_for_reset_envs_only():
    torch.manual_seed(0)
    buf = make_buffer((1, 3), num_envs=64)
    before = buf.delay_steps.clone()
    buf.push(torch.full((64, 2), 0.5))

    reset_idx = torch.arange(0, 64, 2)
    kept_idx = torch.arange(1, 64, 2)
    buf.reset(reset_idx)

    assert torch.equal(buf.delay_steps[kept_idx], before[kept_idx])
    assert buf.delay_steps[reset_idx].min() >= 1
    assert buf.delay_steps[reset_idx].max() <= 3
    assert not torch.equal(buf.delay_steps[reset_idx], before[reset_idx])

    # Nothing queued before the reset reaches a reset env, whatever its new delay.
    for _ in range(3):
        delivered = buf.push(torch.full((64, 2), 0.9))
        assert torch.equal(delivered[reset_idx], torch.full((len(reset_idx), 2), 0.9))


def test_reset_takes_a_bool_mask():
    buf = make_buffer(1)
    queued = torch.full((4, 2), 0.1)
    buf.push(queued)
    buf.reset(torch.tensor([False, True, False, True]))

    expected = queued.clone()
    expected[[1, 3]] = 0.2
    assert torch.equal(buf.push(torch.full((4, 2), 0.2)), expected)


def test_delay_steps_before_build_says_so():
    with pytest.raises(RuntimeError, match="after build"):
        _ = DelayBuffer(2).delay_steps


def test_reset_envs_repeat_their_first_new_value_until_the_delay_catches_up():
    buf = make_buffer(2)
    for value in (1.0, 2.0, 3.0):
        buf.push(torch.full((4, 2), value))
    buf.reset(torch.tensor([0]))
    buf.reset(torch.tensor([2]))  # two resets before a push both count

    delivered = buf.push(torch.full((4, 2), 9.0))
    assert torch.equal(delivered[[0, 2]], torch.full((2, 2), 9.0))
    assert torch.equal(delivered[[1, 3]], torch.full((2, 2), 2.0))


@pytest.mark.parametrize(
    "delay_step",
    [-1, (-1, 2), (2, 1), 1.5, (0, 1.5), (0, 1, 2), True],
)
def test_invalid_delay_step_is_rejected(delay_step):
    with pytest.raises(ValueError):
        DelayBuffer(delay_step)


def test_push_reuses_one_output_tensor_rather_than_allocating():
    """With ten observation entries each pushing every step, a fresh tensor per push
    adds up; the gather lands in a buffer allocated once at build."""
    buf = make_buffer(1)
    first = buf.push(torch.full((4, 2), 0.1))
    second = buf.push(torch.full((4, 2), 0.2))
    assert second is first
    assert torch.equal(second, torch.full((4, 2), 0.1))


def test_a_wraparound_lands_each_env_on_its_own_slot():
    """Many more pushes than slots, with mixed per-env delays, so every row of the
    precomputed gather table is exercised after the ring has wrapped."""
    torch.manual_seed(1)
    num_envs = 8
    buf = make_buffer((0, 3), num_envs=num_envs, size=1)
    delays = buf.delay_steps.clone()
    sent = []
    for t in range(13):
        values = torch.full((num_envs, 1), float(t + 1))
        sent.append(values)
        delivered = buf.push(values)
        for i in range(num_envs):
            origin = t - int(delays[i])
            expected = sent[max(origin, 0)][i]
            assert torch.equal(delivered[i], expected), f"step {t}, env {i}"


def test_the_action_name_still_imports():
    """ActionDelayBuffer was public in 1.2, under both of these paths."""
    from genesis_forge.managers.action import ActionDelayBuffer as action_import
    from genesis_forge.managers.action.action_delay_buffer import (
        ActionDelayBuffer as deep_import,
    )

    assert action_import is ActionDelayBuffer
    assert deep_import is ActionDelayBuffer
    assert issubclass(ActionDelayBuffer, DelayBuffer)


def old_buffer(delay_step):
    """An ActionDelayBuffer, checking that making one warns it's deprecated."""
    with pytest.deprecated_call(match="Use DelayBuffer"):
        return ActionDelayBuffer(delay_step)


def test_the_action_name_keeps_the_1_2_build_keyword():
    buf = old_buffer(1)
    buf.build(num_envs=2, num_actions=3)
    assert buf.push(torch.ones((2, 3))).shape == (2, 3)


def test_the_action_name_returns_a_new_tensor_each_push():
    """In 1.2, push() returned a fresh tensor, so callers could keep it."""
    buf = old_buffer(1)
    buf.build(num_envs=2, num_actions=1)
    first = buf.push(torch.full((2, 1), 1.0))
    second = buf.push(torch.full((2, 1), 2.0))
    assert first is not second
    assert torch.equal(first, torch.full((2, 1), 1.0))
    assert torch.equal(second, torch.full((2, 1), 1.0))


def test_the_action_name_passes_input_through_with_no_delay():
    buf = old_buffer(0)
    buf.build(num_envs=2, num_actions=1)
    actions = torch.ones((2, 1))
    assert buf.push(actions) is actions


def test_the_action_name_needs_a_width_to_build():
    with pytest.raises(TypeError, match="num_actions"):
        old_buffer(1).build(num_envs=2)
