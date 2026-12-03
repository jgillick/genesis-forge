"""The parity gate: does the numpy runtime reproduce the torch pipeline?

This is the load-bearing check of the whole feature. If it can be made to pass
while the two pipelines actually differ, every other guarantee is hollow -- so
several of these tests deliberately break one side and assert the gate notices.
"""

import numpy as np
import pytest
import torch

from genesis_forge.deployment import (
    ParityError,
    capture_environment,
    check_parity,
    parity,
)
from genesis_forge.managers import ObservationManager
from genesis_forge.mdp import observations
from genesis_forge.mdp.observations import current_actions
from genesis_forge_runtime import ObservationAssembler

"""
Agreement on a correct pipeline
"""


def test_parity_passes_for_an_unmodified_environment(deployable_env):
    capture = capture_environment(deployable_env)

    report = check_parity(capture)

    assert report.max_observation_error < 1e-6
    assert all(error < 1e-6 for error in report.max_action_error.values())


def test_parity_passes_with_history_stacking(make_env):
    capture = capture_environment(make_env(history_len=3))

    report = check_parity(capture, ticks=6)

    assert report.max_observation_error < 1e-6


def test_parity_ignores_training_noise(make_env):
    """Noise hardens the policy during training; it is never replayed on a robot."""
    cfg = {
        "gyro": {
            "fn": lambda env: torch.ones((env.num_envs, 3)) * 0.5,
            "scale": 0.25,
            "noise": 0.5,
        }
    }
    capture = capture_environment(make_env(cfg=cfg))

    report = check_parity(capture)

    assert report.max_observation_error < 1e-6


def test_parity_holds_for_a_clipped_entry(make_env):
    """Samples span [-2, 2], so a tighter clip is hit on both sides by both pipelines."""
    cfg = {
        "gyro": {
            "fn": lambda env: torch.ones((env.num_envs, 3)) * 0.5,
            "clip": (-1.0, 1.0),
            "scale": 0.25,
        }
    }
    capture = capture_environment(make_env(cfg=cfg))

    report = check_parity(capture, ticks=6)

    assert report.max_observation_error < 1e-6
    assert capture.manifest.observations.entry("gyro").clip == (-1.0, 1.0)


def test_parity_covers_every_action_manager(deployable_env):
    capture = capture_environment(deployable_env)

    report = check_parity(capture)

    assert set(report.max_action_error) == {"action_manager"}


def test_parity_produces_golden_samples(deployable_env):
    capture = capture_environment(deployable_env)

    report = check_parity(capture, ticks=4)

    assert report.golden["observations"].shape[0] == 4
    assert (
        report.golden["observations"].shape[1]
        == capture.manifest.observations.total_size
    )
    assert report.golden["raw_actions"].shape == (4, capture.manifest.num_actions)
    assert report.golden["joint_targets"].shape == (4, capture.manifest.num_actions)


def test_parity_leaves_the_environment_history_untouched(make_env):
    """Exporting must not disturb an environment someone may still be using."""
    env = make_env(history_len=2)
    manager = env.observation_manager
    manager.get_observations()
    before = [tensor.clone() for tensor in manager._history]

    check_parity(capture_environment(env))

    for saved, live in zip(before, manager._history, strict=True):
        torch.testing.assert_close(saved, live)


"""
Catching real divergence
"""


def test_a_wrong_process_parameter_is_caught_and_named(deployable_env):
    """The gate names the component that diverged."""
    capture = capture_environment(deployable_env)
    # Simulate a hand-written counterpart drifting from process_actions.
    capture.manifest.actions[0].config["scale"] = np.array(
        [0.9, 0.9, 0.9], dtype=np.float32
    )

    with pytest.raises(ParityError) as error:
        check_parity(capture)

    message = str(error.value)
    assert "action_manager" in message
    assert "position" in message
    assert "not written" in message


def test_a_wrong_observation_scale_is_caught(deployable_env):
    capture = capture_environment(deployable_env)
    entries = list(capture.manifest.observations.entries)
    entries[0] = type(entries[0])(**{**entries[0].__dict__, "scale": 99.0})
    object.__setattr__(capture.manifest.observations, "entries", tuple(entries))

    with pytest.raises(ParityError) as error:
        check_parity(capture)

    assert "observation assembly" in str(error.value)


def test_a_reversed_history_order_is_caught(make_env, monkeypatch):
    """Multi-tick comparison is what catches ordering bugs a single tick cannot."""

    class ReversedHistoryAssembler(ObservationAssembler):
        def assemble(self, values=None):
            vector = super().assemble(values)
            width = self._layout.single_size
            chunks = [vector[i : i + width] for i in range(0, vector.size, width)]
            return np.concatenate(list(reversed(chunks)))

    # Patch where it is looked up, not where it is defined.
    monkeypatch.setattr(parity, "ObservationAssembler", ReversedHistoryAssembler)
    capture = capture_environment(make_env(history_len=2))

    with pytest.raises(ParityError) as error:
        check_parity(capture, ticks=4)

    assert "observation assembly" in str(error.value)


def test_a_swapped_entry_order_is_caught(deployable_env):
    capture = capture_environment(deployable_env)
    reversed_entries = tuple(reversed(capture.manifest.observations.entries))
    object.__setattr__(capture.manifest.observations, "entries", reversed_entries)

    with pytest.raises(ParityError):
        check_parity(capture)


def test_a_missing_clip_is_caught(deployable_env):
    """Clip-boundary samples exist precisely to catch this."""
    capture = capture_environment(deployable_env)
    del capture.manifest.actions[0].config["clip_high"]

    with pytest.raises(ParityError) as error:
        check_parity(capture)

    assert "action_manager" in str(error.value)


def test_the_error_reports_the_worst_index_and_both_values(deployable_env):
    capture = capture_environment(deployable_env)
    capture.manifest.actions[0].config["offset"] = np.array(
        [0.1, 5.0, 0.3], dtype=np.float32
    )

    with pytest.raises(ParityError) as error:
        check_parity(capture)

    message = str(error.value)
    assert "at index" in message
    assert "deployment produced" in message
    assert "training produced" in message


"""
Reproducibility
"""


def test_the_same_seed_produces_the_same_samples(deployable_env):
    capture = capture_environment(deployable_env)

    first = check_parity(capture, seed=7).golden["raw_actions"]
    second = check_parity(capture, seed=7).golden["raw_actions"]

    np.testing.assert_array_equal(first, second)


def test_different_seeds_produce_different_samples(deployable_env):
    capture = capture_environment(deployable_env)

    first = check_parity(capture, seed=1).golden["raw_actions"]
    second = check_parity(capture, seed=2).golden["raw_actions"]

    assert not np.array_equal(first, second)


"""
Auto-filled entries
"""


def test_parity_handles_auto_filled_observations(make_env):
    env = make_env()
    manager = ObservationManager(
        env,
        cfg={
            "gyro": {"fn": lambda env: torch.ones((env.num_envs, 3)) * 0.5},
            "actions": {"fn": current_actions()},
        },
    )
    env.managers["observation"] = [manager]
    env.observation_manager = manager
    env.actions = torch.zeros((env.num_envs, 3))
    manager.build()

    report = check_parity(capture_environment(env))

    assert report.max_observation_error < 1e-6


"""
Padding and delayed entries
"""


def test_parity_holds_with_padding_in_the_middle(make_env):
    """The padding reaches the manifest with its name and offset, marked so the robot
    doesn't supply it, and both sides put zeros in the same place."""
    cfg = {
        "gyro": {"fn": lambda env: torch.ones((env.num_envs, 3)) * 0.5},
        "head_cmd": {"fn": observations.padding(size=4)},
        "dof_pos": {"fn": lambda env: torch.ones((env.num_envs, 3)) * 0.2},
    }
    capture = capture_environment(make_env(cfg=cfg))

    entries = capture.manifest.observations.entries
    assert [(entry.name, entry.size) for entry in entries] == [
        ("gyro", 3),
        ("head_cmd", 4),
        ("dof_pos", 3),
    ]
    assert [entry.padding for entry in entries] == [False, True, False]
    assert capture.manifest.observations.single_size == 10
    assert check_parity(capture).max_observation_error < 1e-6


def test_parity_holds_for_clipped_and_scaled_padding(make_env):
    """A clip that excludes zero moves the padding off zero, on both sides alike."""
    cfg = {
        "head_cmd": {
            "fn": observations.padding(size=2),
            "clip": (0.5, 1.0),
            "scale": 2.0,
        },
    }
    capture = capture_environment(make_env(cfg=cfg))

    assert check_parity(capture).max_observation_error < 1e-6


def test_parity_ignores_a_training_delay(make_env):
    """Delay is simulation-only, like noise: the robot supplies its own latency."""
    cfg = {
        "gyro": {
            "fn": lambda env: torch.ones((env.num_envs, 3)) * 0.5,
            "delay": (0, 2),
        },
    }
    capture = capture_environment(make_env(cfg=cfg))

    assert check_parity(capture, ticks=6).max_observation_error < 1e-6
