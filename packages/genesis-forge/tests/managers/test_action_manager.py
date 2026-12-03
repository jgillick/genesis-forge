"""Behavior of the action managers: BaseActionManager (via a concrete subclass),
PositionActionManager, and PositionWithinLimitsActionManager.

Uses a FakeActuatorManager -- no Genesis scene is built. DOF indices are chosen to
differ from their column position in the fake actuator's buffers (e.g. FL_hip is
dof index 100, not 0), so tests can tell apart `dofs_idx` (the real actuator DOF
indices) from `actuator_dof_filter` (the positional index into the actuator's own
per-DOF buffers) rather than have the two coincide by accident.
"""

import pytest
import torch

from genesis_forge.managers import (
    PositionActionManager,
    PositionWithinLimitsActionManager,
    TorqueActionManager,
    VelocityActionManager,
)
from genesis_forge.managers.action.base import BaseActionManager


class FakeActuatorManager:
    def __init__(
        self,
        dofs,
        default_pos,
        lower,
        upper,
        position=None,
        velocity=None,
        force=None,
        control_force=None,
        force_range=None,
    ):
        self.dofs = dofs
        self._idx_to_col = {idx: col for col, idx in enumerate(dofs.values())}
        self.default_dofs_pos = default_pos
        self._lower = lower
        self._upper = upper
        self._position = position
        self._velocity = velocity
        self._force = force
        self._control_force = control_force
        self._force_range = force_range
        self.control_calls = []

    def _cols(self, dofs_idx):
        return [self._idx_to_col[int(i)] for i in dofs_idx]

    def get_dofs_nominal_force_range(self):
        if self._force_range is None:
            n = len(self.dofs)
            return torch.full((n,), float("-inf")), torch.full((n,), float("inf"))
        return self._force_range

    def get_dofs_limits(self, dofs_idx):
        cols = self._cols(dofs_idx)
        return self._lower[cols], self._upper[cols]

    def get_dofs_position(self, dofs_idx):
        return self._position[:, self._cols(dofs_idx)]

    def get_dofs_velocity(self, clip=None, dofs_idx=None):
        vel = self._velocity[:, self._cols(dofs_idx)]
        if clip is not None:
            vel = vel.clamp(*clip)
        return vel

    def get_dofs_force(self, clip_to_max_force=False, dofs_idx=None):
        return self._force[:, self._cols(dofs_idx)]

    def get_dofs_control_force(self, clip_to_max_force=False, dofs_idx=None):
        return self._control_force[:, self._cols(dofs_idx)]

    def control_dofs_position(self, position, dofs_idx):
        self.control_calls.append((position.clone(), list(dofs_idx)))

    def control_dofs_velocity(self, velocity, dofs_idx):
        self.control_calls.append((velocity.clone(), list(dofs_idx)))

    def control_dofs_force(self, force, dofs_idx):
        self.control_calls.append((force.clone(), list(dofs_idx)))


def make_actuator_manager(
    num_envs=4,
    position=None,
    velocity=None,
    force=None,
    control_force=None,
    force_range=None,
):
    dofs = {"FL_hip": 100, "FL_knee": 101, "FR_hip": 102}
    default_pos = torch.tensor([[0.1, 0.2, 0.3]] * num_envs)
    lower = torch.tensor([-1.0, -1.5, -2.0])
    upper = torch.tensor([1.0, 1.5, 2.0])
    return FakeActuatorManager(
        dofs,
        default_pos,
        lower,
        upper,
        position,
        velocity,
        force,
        control_force,
        force_range,
    )


"""
BaseActionManager -- construction and DOF filtering
"""


def test_requires_an_actuator_manager(env):
    with pytest.raises(ValueError, match="No ActuatorManager provided"):
        BaseActionManager(env)


def test_build_filters_dofs_by_pattern_preserving_actuator_order(env):
    actuator = make_actuator_manager()
    mgr = PositionActionManager(
        env, actuator_manager=actuator, actuator_joints=["FL_.*"]
    )
    mgr.build()

    assert mgr.dofs == {"FL_hip": 100, "FL_knee": 101}
    assert mgr.dofs_idx == [100, 101]
    assert torch.equal(mgr.actuator_dof_filter, torch.tensor([0, 1], dtype=torch.int32))
    assert mgr.num_actions == 2


def test_build_default_joints_selects_every_dof(env):
    actuator = make_actuator_manager()
    mgr = PositionActionManager(env, actuator_manager=actuator)
    mgr.build()

    assert mgr.num_actions == 3


def test_action_space_shape_matches_num_actions(env):
    actuator = make_actuator_manager()
    mgr = PositionActionManager(
        env, actuator_manager=actuator, actuator_joints=["FL_.*"]
    )
    mgr.build()

    assert mgr.action_space.shape == (2,)


"""
BaseActionManager -- actions buffers
"""


def test_actions_default_to_zero_before_any_step(env):
    actuator = make_actuator_manager()
    mgr = PositionActionManager(
        env, actuator_manager=actuator, actuator_joints=["FL_.*"]
    )
    mgr.build()

    assert torch.equal(mgr.actions, torch.zeros((env.num_envs, 2)))
    assert torch.equal(mgr.raw_actions, torch.zeros((env.num_envs, 2)))
    assert torch.equal(mgr.last_actions, torch.zeros((env.num_envs, 2)))


def test_step_records_actions_and_shifts_last_actions(env):
    actuator = make_actuator_manager()
    mgr = PositionActionManager(
        env,
        actuator_manager=actuator,
        actuator_joints=["FL_.*"],
        use_default_offset=False,
        offset=0.0,
        scale=1.0,
    )
    mgr.build()

    first = torch.tensor([[0.1, 0.2]] * env.num_envs)
    mgr.step(first)
    assert torch.equal(mgr.raw_actions, first)
    assert torch.equal(mgr.actions, first)
    assert torch.equal(mgr.last_actions, torch.zeros_like(first))

    second = torch.tensor([[0.3, 0.4]] * env.num_envs)
    mgr.step(second)
    assert torch.equal(mgr.last_actions, first)
    assert torch.equal(mgr.actions, second)


def test_step_delays_actions_by_delay_step(env):
    """A step's action doesn't reach `.actions` until `delay_step` steps later."""
    actuator = make_actuator_manager()
    mgr = PositionActionManager(
        env,
        actuator_manager=actuator,
        actuator_joints=["FL_.*"],
        use_default_offset=False,
        offset=0.0,
        scale=1.0,
        delay_step=2,
    )
    mgr.build()  # seeds the delay buffer with 2 zero placeholders

    a = torch.full((env.num_envs, 2), 0.1)
    b = torch.full((env.num_envs, 2), 0.2)

    mgr.step(a)
    assert torch.equal(mgr.actions, torch.zeros((env.num_envs, 2)))

    mgr.step(b)
    assert torch.equal(mgr.actions, torch.zeros((env.num_envs, 2)))

    mgr.step(torch.full((env.num_envs, 2), 0.3))
    assert torch.equal(mgr.actions, a)

    mgr.step(torch.full((env.num_envs, 2), 0.4))
    assert torch.equal(mgr.actions, b)


def test_reset_without_delay_step_is_a_noop(env):
    actuator = make_actuator_manager()
    mgr = PositionActionManager(
        env, actuator_manager=actuator, actuator_joints=["FL_.*"]
    )
    mgr.build()
    mgr.reset(None)  # must not raise


def test_get_actions_dict_maps_dof_names_to_python_floats(env):
    actuator = make_actuator_manager()
    mgr = PositionActionManager(
        env,
        actuator_manager=actuator,
        actuator_joints=["FL_.*"],
        use_default_offset=False,
        offset=0.0,
        scale=1.0,
    )
    mgr.build()
    mgr.step(torch.tensor([[0.1, 0.2], [0.3, 0.4]]))

    assert mgr.get_actions_dict(0) == {
        "FL_hip": pytest.approx(0.1),
        "FL_knee": pytest.approx(0.2),
    }
    assert mgr.get_actions_dict(1) == {
        "FL_hip": pytest.approx(0.3),
        "FL_knee": pytest.approx(0.4),
    }


"""
BaseActionManager -- DOF convenience wrappers use the filtered dofs_idx
"""


def test_get_dofs_wrappers_use_the_filtered_dofs_idx(env):
    actuator = make_actuator_manager(
        position=torch.tensor([[1.0, 2.0, 3.0]] * env.num_envs),
        velocity=torch.tensor([[4.0, 5.0, 6.0]] * env.num_envs),
        force=torch.tensor([[7.0, 8.0, 9.0]] * env.num_envs),
        control_force=torch.tensor([[10.0, 11.0, 12.0]] * env.num_envs),
    )
    mgr = PositionActionManager(
        env, actuator_manager=actuator, actuator_joints=["FL_.*"]
    )
    mgr.build()

    assert torch.equal(
        mgr.get_dofs_position(), torch.tensor([[1.0, 2.0]] * env.num_envs)
    )
    assert torch.equal(
        mgr.get_dofs_velocity(), torch.tensor([[4.0, 5.0]] * env.num_envs)
    )
    assert torch.equal(mgr.get_dofs_force(), torch.tensor([[7.0, 8.0]] * env.num_envs))
    assert torch.equal(
        mgr.get_dofs_control_force(), torch.tensor([[10.0, 11.0]] * env.num_envs)
    )


def test_base_send_actions_to_simulation_is_not_implemented(env):
    actuator = make_actuator_manager()
    mgr = BaseActionManager(env, actuator_manager=actuator, actuator_joints=["FL_.*"])
    mgr.build()
    with pytest.raises(NotImplementedError):
        mgr.send_actions_to_simulation(None)


def test_base_process_actions_is_not_implemented(env):
    actuator = make_actuator_manager()
    mgr = BaseActionManager(env, actuator_manager=actuator, actuator_joints=["FL_.*"])
    mgr.build()
    with pytest.raises(NotImplementedError):
        mgr.process_actions(torch.tensor([[0.0]] * env.num_envs))


"""
PositionActionManager -- default_dofs_pos and construction validation
"""


def test_default_dofs_pos_uses_the_actuator_dof_filter(env):
    actuator = make_actuator_manager()
    mgr = PositionActionManager(
        env, actuator_manager=actuator, actuator_joints=["FR_.*"]
    )
    mgr.build()

    assert torch.allclose(mgr.default_dofs_pos, torch.tensor([[0.3]] * env.num_envs))


def test_use_default_offset_with_nonzero_offset_raises(env):
    actuator = make_actuator_manager()
    with pytest.raises(
        ValueError, match="Cannot set both use_default_offset and offset"
    ):
        PositionActionManager(
            env, actuator_manager=actuator, use_default_offset=True, offset=1.0
        )


"""
PositionActionManager -- process_actions: scale + offset, then clamp to limits
"""


def test_process_actions_scales_offsets_and_clamps_to_limits(env):
    actuator = make_actuator_manager()
    mgr = PositionActionManager(
        env,
        actuator_manager=actuator,
        actuator_joints=["FL_.*"],
        scale={"FL_hip": 2.0, "FL_knee": 0.5},
        use_default_offset=True,
    )
    mgr.build()

    # FL_hip: 10*2.0 + default_pos(0.1) = 20.1 -> clamped to upper limit 1.0
    # FL_knee: 10*0.5 + default_pos(0.2) = 5.2 -> clamped to upper limit 1.5
    processed = mgr.process_actions(torch.tensor([[10.0, 10.0]] * env.num_envs))
    assert torch.allclose(processed, torch.tensor([[1.0, 1.5]] * env.num_envs))


def test_soft_limit_scale_factor_shrinks_the_clip_range_around_the_midpoint(env):
    actuator = make_actuator_manager()  # FL_hip limits [-1, 1] -> midpoint 0
    mgr = PositionActionManager(
        env,
        actuator_manager=actuator,
        actuator_joints=["FL_hip"],
        use_default_offset=False,
        offset=0.0,
        scale=1.0,
        soft_limit_scale_factor=0.5,
    )
    mgr.build()

    processed = mgr.process_actions(torch.tensor([[10.0]] * env.num_envs))
    assert torch.allclose(processed, torch.tensor([[0.5]] * env.num_envs))


def test_custom_clip_overrides_the_default_limit_based_clip(env):
    actuator = make_actuator_manager()
    mgr = PositionActionManager(
        env,
        actuator_manager=actuator,
        actuator_joints=["FL_hip"],
        use_default_offset=False,
        offset=0.0,
        scale=1.0,
        clip={"FL_hip": (-0.2, 0.2)},
    )
    mgr.build()

    processed = mgr.process_actions(torch.tensor([[10.0]] * env.num_envs))
    assert torch.allclose(processed, torch.tensor([[0.2]] * env.num_envs))


def test_send_actions_to_simulation_controls_the_actuator(env):
    actuator = make_actuator_manager()
    mgr = PositionActionManager(
        env,
        actuator_manager=actuator,
        actuator_joints=["FL_.*"],
        use_default_offset=False,
        offset=0.0,
        scale=1.0,
    )
    mgr.build()
    actions = mgr.step(torch.tensor([[0.1, 0.2]] * env.num_envs))
    mgr.send_actions_to_simulation(actions)

    position, dofs_idx = actuator.control_calls[0]
    assert dofs_idx == [100, 101]
    assert torch.allclose(position, actions)


"""
PositionWithinLimitsActionManager -- maps [-1, 1] to the DOF's position limits
"""


def test_within_limits_maps_full_range_to_dof_limits(env):
    actuator = make_actuator_manager()  # FL_hip [-1, 1], FL_knee [-1.5, 1.5]
    mgr = PositionWithinLimitsActionManager(
        env, actuator_manager=actuator, actuator_joints=["FL_.*"]
    )
    mgr.build()

    processed = mgr.process_actions(torch.tensor([[1.0, -1.0]] * env.num_envs))
    assert torch.allclose(processed, torch.tensor([[1.0, -1.5]] * env.num_envs))

    processed_zero = mgr.process_actions(torch.tensor([[0.0, 0.0]] * env.num_envs))
    assert torch.allclose(processed_zero, torch.tensor([[0.0, 0.0]] * env.num_envs))


def test_within_limits_clamps_actions_outside_the_unit_range(env):
    actuator = make_actuator_manager()
    mgr = PositionWithinLimitsActionManager(
        env, actuator_manager=actuator, actuator_joints=["FL_hip"]
    )
    mgr.build()

    processed = mgr.process_actions(torch.tensor([[5.0]] * env.num_envs))
    assert torch.allclose(processed, torch.tensor([[1.0]] * env.num_envs))


def test_within_limits_custom_limit_overrides_a_dof(env):
    actuator = make_actuator_manager()
    mgr = PositionWithinLimitsActionManager(
        env,
        actuator_manager=actuator,
        actuator_joints=["FL_hip"],
        limit={"FL_hip": (-0.5, 0.5)},
    )
    mgr.build()

    processed = mgr.process_actions(torch.tensor([[1.0]] * env.num_envs))
    assert torch.allclose(processed, torch.tensor([[0.5]] * env.num_envs))


def test_within_limits_soft_limit_scale_factor_shrinks_the_range(env):
    actuator = make_actuator_manager()  # FL_hip [-1, 1] -> midpoint 0
    mgr = PositionWithinLimitsActionManager(
        env,
        actuator_manager=actuator,
        actuator_joints=["FL_hip"],
        soft_limit_scale_factor=0.5,
    )
    mgr.build()

    processed = mgr.process_actions(torch.tensor([[1.0]] * env.num_envs))
    assert torch.allclose(processed, torch.tensor([[0.5]] * env.num_envs))


"""
VelocityActionManager -- construction, DOF filtering, and clip validation
"""


def test_velocity_manager_clip_defaults_to_unbounded(env):
    actuator = make_actuator_manager()
    mgr = VelocityActionManager(
        env, actuator_manager=actuator, actuator_joints=["FL_hip"]
    )
    mgr.build()

    processed = mgr.process_actions(torch.tensor([[1e9]] * env.num_envs))
    assert torch.allclose(processed, torch.tensor([[1e9]] * env.num_envs))


def test_velocity_manager_dof_uncovered_by_clip_dict_is_left_unbounded(env):
    actuator = make_actuator_manager()
    mgr = VelocityActionManager(
        env,
        actuator_manager=actuator,
        actuator_joints=["FL_.*"],
        clip={"FL_hip": (-16.0, 16.0)},  # FL_knee is uncovered
    )
    mgr.build()

    processed = mgr.process_actions(torch.tensor([[100.0, 1e9]] * env.num_envs))
    assert torch.allclose(processed, torch.tensor([[16.0, 1e9]] * env.num_envs))


def test_velocity_manager_build_filters_dofs_by_pattern_preserving_actuator_order(env):
    actuator = make_actuator_manager()
    mgr = VelocityActionManager(
        env, actuator_manager=actuator, actuator_joints=["FL_.*"], clip=(-16.0, 16.0)
    )
    mgr.build()

    assert mgr.dofs == {"FL_hip": 100, "FL_knee": 101}
    assert mgr.dofs_idx == [100, 101]
    assert torch.equal(mgr.actuator_dof_filter, torch.tensor([0, 1], dtype=torch.int32))


"""
VelocityActionManager -- process_actions: scale + offset, then clamp to `clip`
"""


def test_velocity_manager_process_actions_scales_offsets_and_clamps(env):
    actuator = make_actuator_manager()
    mgr = VelocityActionManager(
        env,
        actuator_manager=actuator,
        actuator_joints=["FL_.*"],
        scale={"FL_hip": 2.0, "FL_knee": 0.5},
        offset={"FL_hip": 1.0, "FL_knee": 0.0},
        clip=(-16.0, 16.0),
    )
    mgr.build()

    # FL_hip: 5*2.0 + 1.0 = 11.0 (within clip)
    # FL_knee: 5*0.5 + 0.0 = 2.5 (within clip)
    processed = mgr.process_actions(torch.tensor([[5.0, 5.0]] * env.num_envs))
    assert torch.allclose(processed, torch.tensor([[11.0, 2.5]] * env.num_envs))


def test_velocity_manager_clamps_actions_outside_clip_to_the_boundary(env):
    actuator = make_actuator_manager()
    mgr = VelocityActionManager(
        env,
        actuator_manager=actuator,
        actuator_joints=["FL_hip"],
        clip=(-16.0, 16.0),
    )
    mgr.build()

    processed = mgr.process_actions(torch.tensor([[100.0]] * env.num_envs))
    assert torch.allclose(processed, torch.tensor([[16.0]] * env.num_envs))


def test_velocity_manager_per_dof_clip_override(env):
    actuator = make_actuator_manager()
    mgr = VelocityActionManager(
        env,
        actuator_manager=actuator,
        actuator_joints=["FL_.*"],
        clip={"FL_hip": (-16.0, 16.0), "FL_knee": (-1.0, 1.0)},
    )
    mgr.build()

    processed = mgr.process_actions(torch.tensor([[100.0, 100.0]] * env.num_envs))
    assert torch.allclose(processed, torch.tensor([[16.0, 1.0]] * env.num_envs))


"""
VelocityActionManager -- send_actions_to_simulation
"""


def test_velocity_manager_send_actions_to_simulation_controls_the_actuator(env):
    actuator = make_actuator_manager()
    mgr = VelocityActionManager(
        env,
        actuator_manager=actuator,
        actuator_joints=["FL_.*"],
        clip=(-16.0, 16.0),
    )
    mgr.build()
    actions = mgr.step(torch.tensor([[1.0, 2.0]] * env.num_envs))
    mgr.send_actions_to_simulation(actions)

    velocity, dofs_idx = actuator.control_calls[0]
    assert dofs_idx == [100, 101]
    assert torch.allclose(velocity, actions)


"""
TorqueActionManager -- process_actions and send_actions_to_simulation
"""


def test_torque_manager_clip_defaults_to_unbounded(env):
    actuator = make_actuator_manager()
    mgr = TorqueActionManager(
        env, actuator_manager=actuator, actuator_joints=["FL_hip"]
    )
    mgr.build()

    processed = mgr.process_actions(torch.tensor([[1e9]] * env.num_envs))
    assert torch.allclose(processed, torch.tensor([[1e9]] * env.num_envs))


def test_torque_manager_clip_defaults_to_the_actuators_max_force(env):
    # FL_knee has no max_force, so it stays unbounded
    actuator = make_actuator_manager(
        force_range=(
            torch.tensor([-8.0, float("-inf"), -4.0]),
            torch.tensor([8.0, float("inf"), 2.0]),
        )
    )
    mgr = TorqueActionManager(env, actuator_manager=actuator)
    mgr.build()

    processed = mgr.process_actions(torch.tensor([[100.0, 1e9, -100.0]] * env.num_envs))
    assert torch.allclose(processed, torch.tensor([[8.0, 1e9, -4.0]] * env.num_envs))


def test_torque_manager_max_force_fallback_follows_the_controlled_joints(env):
    """The fallback is read in actuator order, then filtered to this manager's joints."""
    actuator = make_actuator_manager(
        force_range=(torch.tensor([-1.0, -2.0, -3.0]), torch.tensor([1.0, 2.0, 3.0]))
    )
    mgr = TorqueActionManager(env, actuator_manager=actuator, actuator_joints="FR_hip")
    mgr.build()

    processed = mgr.process_actions(torch.tensor([[100.0]] * env.num_envs))
    assert torch.allclose(processed, torch.tensor([[3.0]] * env.num_envs))


def test_torque_manager_with_action_groups_keeps_clip_and_scale_per_joint(env):
    actuator = make_actuator_manager(
        force_range=(torch.tensor([-1.0, -2.0, -3.0]), torch.tensor([1.0, 2.0, 3.0]))
    )
    mgr = TorqueActionManager(
        env,
        actuator_manager=actuator,
        action_groups=[["FL_hip", "FR_hip"], ["FL_knee"]],
        scale={"FL_hip": 2.0, "FR_hip": -2.0, "FL_knee": 1.0},
    )
    mgr.build()
    assert mgr.num_actions == 2

    mgr.step(torch.tensor([[1.0, 5.0]] * env.num_envs))

    # DOF order is FL_hip, FL_knee, FR_hip. The hip action (1.0) drives both hips:
    # FL_hip 2.0 is clipped to 1.0, FR_hip -2.0 is within 3.0. The knee's 5.0 is
    # clipped to 2.0.
    expected = torch.tensor([[1.0, 2.0, -2.0]] * env.num_envs)
    assert torch.allclose(mgr.actions, expected)


def test_torque_manager_explicit_clip_overrides_max_force_per_joint(env):
    actuator = make_actuator_manager(
        force_range=(torch.full((3,), -8.0), torch.full((3,), 8.0))
    )
    mgr = TorqueActionManager(
        env,
        actuator_manager=actuator,
        actuator_joints=["FL_.*"],
        clip={"FL_hip": (-2.0, 2.0)},  # FL_knee falls back to max_force
    )
    mgr.build()

    processed = mgr.process_actions(torch.tensor([[100.0, 100.0]] * env.num_envs))
    assert torch.allclose(processed, torch.tensor([[2.0, 8.0]] * env.num_envs))


def test_torque_manager_process_actions_scales_offsets_and_clamps(env):
    actuator = make_actuator_manager()
    mgr = TorqueActionManager(
        env,
        actuator_manager=actuator,
        actuator_joints=["FL_.*"],
        scale={"FL_hip": 2.0, "FL_knee": 4.0},
        offset={"FL_hip": 1.0, "FL_knee": 0.0},
        clip=(-8.0, 8.0),
    )
    mgr.build()

    # FL_hip: 1*2.0 + 1.0 = 3.0 (within clip)
    # FL_knee: 5*4.0 + 0.0 = 20.0, clamped to 8.0
    processed = mgr.process_actions(torch.tensor([[1.0, 5.0]] * env.num_envs))
    assert torch.allclose(processed, torch.tensor([[3.0, 8.0]] * env.num_envs))


def test_torque_manager_send_actions_to_simulation_applies_force(env):
    actuator = make_actuator_manager()
    mgr = TorqueActionManager(
        env,
        actuator_manager=actuator,
        actuator_joints=["FL_.*"],
        clip=(-8.0, 8.0),
    )
    mgr.build()
    actions = mgr.step(torch.tensor([[1.0, 2.0]] * env.num_envs))
    mgr.send_actions_to_simulation(actions)

    force, dofs_idx = actuator.control_calls[0]
    assert dofs_idx == [100, 101]
    assert torch.allclose(force, actions)


def make_delayed_manager(env, delay_step):
    mgr = PositionActionManager(
        env,
        actuator_manager=make_actuator_manager(),
        actuator_joints=["FL_.*"],
        use_default_offset=False,
        offset=0.0,
        scale=1.0,
        delay_step=delay_step,
    )
    mgr.build()
    return mgr


def test_reset_clears_delayed_actions_for_reset_envs(env):
    """Actions queued before a reset are not delivered to the reset envs afterwards."""
    mgr = make_delayed_manager(env, delay_step=1)
    queued = torch.full((env.num_envs, 2), 0.1)
    mgr.step(queued)
    mgr.reset(torch.tensor([1]))

    mgr.step(torch.full((env.num_envs, 2), 0.2))
    expected = queued.clone()
    expected[1] = 0.0
    assert torch.equal(mgr.actions, expected)


def test_an_invalid_delay_step_names_the_argument(env):
    with pytest.raises(
        ValueError, match="Invalid delay_step: delay cannot be negative"
    ):
        make_delayed_manager(env, delay_step=-1)


def test_reset_clears_last_actions_for_reset_envs(env):
    mgr = make_delayed_manager(env, delay_step=0)
    mgr.step(torch.full((env.num_envs, 2), 0.1))
    mgr.step(torch.full((env.num_envs, 2), 0.2))
    mgr.reset(torch.tensor([0, 2]))

    expected = torch.full((env.num_envs, 2), 0.1)
    expected[[0, 2]] = 0.0
    assert torch.equal(mgr.last_actions, expected)

    # The next step must not copy the pre-reset actions back into last_actions
    # for the reset envs.
    mgr.step(torch.full((env.num_envs, 2), 0.3))
    expected = torch.full((env.num_envs, 2), 0.2)
    expected[[0, 2]] = 0.0
    assert torch.equal(mgr.last_actions, expected)


def test_reset_clears_current_and_raw_actions_for_reset_envs(env):
    mgr = make_delayed_manager(env, delay_step=0)
    mgr.step(torch.full((env.num_envs, 2), 0.2))
    mgr.reset(torch.tensor([1]))

    expected = torch.full((env.num_envs, 2), 0.2)
    expected[1] = 0.0
    assert torch.equal(mgr.actions, expected)
    assert torch.equal(mgr.raw_actions, expected)


def test_delay_buffer_holds_a_copy_of_the_actions(env):
    """Mutating the caller's tensor after a step doesn't change the queued action."""
    mgr = make_delayed_manager(env, delay_step=1)
    actions = torch.full((env.num_envs, 2), 0.1)
    mgr.step(actions)
    actions.fill_(0.9)

    mgr.step(torch.zeros((env.num_envs, 2)))
    assert torch.equal(mgr.actions, torch.full((env.num_envs, 2), 0.1))


def test_raw_actions_are_the_emitted_actions_even_with_a_delay(env):
    """The policy observes what it emitted; only the actuators see the delayed value."""
    mgr = make_delayed_manager(env, delay_step=1)
    a = torch.full((env.num_envs, 2), 0.1)
    b = torch.full((env.num_envs, 2), 0.2)

    mgr.step(a)
    assert torch.equal(mgr.raw_actions, a)
    assert torch.equal(mgr.actions, torch.zeros((env.num_envs, 2)))

    mgr.step(b)
    assert torch.equal(mgr.raw_actions, b)
    assert torch.equal(mgr.actions, a)


def test_delay_step_range_is_exposed_on_the_manager(env):
    """The manager's `delay` is the buffer built for it, per-env delays included."""
    mgr = make_delayed_manager(env, delay_step=(1, 2))
    assert mgr.delay.range == (1, 2)
    assert mgr.delay.delay_steps.shape == (env.num_envs,)


def test_invalid_delay_step_is_rejected_at_construction(env):
    with pytest.raises(ValueError):
        PositionActionManager(
            env,
            actuator_manager=make_actuator_manager(),
            actuator_joints=["FL_.*"],
            delay_step=(2, 1),
        )


"""
BaseActionManager -- action groups
"""


def test_action_groups_give_one_action_per_group(env):
    actuator = make_actuator_manager()
    mgr = VelocityActionManager(
        env,
        actuator_manager=actuator,
        action_groups=[["FL_hip", "FL_knee"], ["FR_hip"]],
    )
    mgr.build()

    # Three DOFs, but the policy only supplies two values
    assert mgr.num_dofs == 3
    assert mgr.num_actions == 2
    assert mgr.action_space.shape == (2,)


def test_action_groups_send_one_action_to_every_dof_in_the_group(env):
    actuator = make_actuator_manager()
    mgr = VelocityActionManager(
        env,
        actuator_manager=actuator,
        action_groups=[["FL_hip", "FL_knee"], ["FR_hip"]],
    )
    mgr.build()

    mgr.step(torch.tensor([[0.5, -0.5]] * env.num_envs))

    # The first action drives both FL joints, the second drives FR on its own
    assert torch.allclose(mgr.actions, torch.tensor([[0.5, 0.5, -0.5]] * env.num_envs))


def test_action_groups_accept_regular_expressions(env):
    actuator = make_actuator_manager()
    mgr = VelocityActionManager(
        env,
        actuator_manager=actuator,
        action_groups=["FL_.*", "FR_.*"],
    )
    mgr.build()

    mgr.step(torch.tensor([[1.0, 2.0]] * env.num_envs))

    assert torch.allclose(mgr.actions, torch.tensor([[1.0, 1.0, 2.0]] * env.num_envs))


def test_action_groups_reject_a_joint_left_out_of_every_group(env):
    """Silently leaving a joint undriven would be a very quiet bug."""
    actuator = make_actuator_manager()
    mgr = VelocityActionManager(
        env, actuator_manager=actuator, action_groups=[["FL_hip", "FL_knee"]]
    )

    with pytest.raises(ValueError, match="not in any action group"):
        mgr.build()


def test_action_groups_reject_a_joint_in_two_groups(env):
    actuator = make_actuator_manager()
    mgr = VelocityActionManager(
        env, actuator_manager=actuator, action_groups=["FL_.*", ".*_hip"]
    )

    with pytest.raises(ValueError, match="more than one action group"):
        mgr.build()


def test_without_action_groups_every_dof_keeps_its_own_action(env):
    actuator = make_actuator_manager()
    mgr = VelocityActionManager(env, actuator_manager=actuator)
    mgr.build()

    assert mgr.num_actions == mgr.num_dofs == 3

    mgr.step(torch.tensor([[1.0, 2.0, 3.0]] * env.num_envs))
    assert torch.allclose(mgr.actions, torch.tensor([[1.0, 2.0, 3.0]] * env.num_envs))
