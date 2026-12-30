"""
Numerical behavior of the reward functions in genesis_forge.mdp.rewards.

Training runs are stochastic, so these pin each function against hand-computed
values instead. Entities and managers are faked -- no Genesis scene is built.
"""

import math

import pytest
import torch
from genesis.utils.geom import xyz_to_quat
from helpers import FakeVelCmd, built

from genesis_forge.managers import AttitudeCommandManager
from genesis_forge.managers.config import ConfigItem
from genesis_forge.mdp import rewards


class FakeBody:
    def __init__(self, pos):
        self._pos = pos

    def get_pos(self):
        return self._pos


class FakeContactManager:
    def __init__(self, contacts):
        self.contacts = contacts


"""
Aliveness
"""


def test_is_alive_rewards_envs_that_did_not_terminate(env):
    env.extras["terminations"] = torch.tensor([False, True, False])
    fn = built(rewards.is_alive(), env)

    assert torch.equal(fn(env), torch.tensor([1.0, 0.0, 1.0]))


def test_terminated_penalizes_envs_that_did_terminate(env):
    env.extras["terminations"] = torch.tensor([False, True, False])
    fn = built(rewards.terminated(), env)

    assert torch.equal(fn(env), torch.tensor([0.0, 1.0, 0.0]))


"""
base_height
"""


def test_base_height_squares_the_offset(env):
    env.robot = FakeBody(torch.tensor([[0.0, 0.0, 0.35], [0.0, 0.0, 0.25]]))
    fn = built(rewards.base_height(target_height=0.3, entity=env.robot), env)

    assert torch.allclose(fn(env), torch.tensor([0.0025, 0.0025]), atol=1e-6)


def test_base_height_responds_to_a_param_change(env):
    env.robot = FakeBody(torch.tensor([[0.0, 0.0, 0.35], [0.0, 0.0, 0.25]]))
    fn = built(rewards.base_height(target_height=0.3, entity=env.robot), env)

    fn.target_height = 0.25

    assert torch.allclose(fn(env), torch.tensor([0.01, 0.0]), atol=1e-6)


def test_base_height_uses_entity_manager_when_given(env):
    class Mgr:
        entity = FakeBody(torch.tensor([[0.0, 0.0, 0.5]]))

    fn = built(rewards.base_height(target_height=0.3, entity_manager=Mgr()), env)
    assert torch.allclose(fn(env), torch.tensor([0.04]), atol=1e-6)


"""
base_height_exp
"""


def test_base_height_exp_is_one_at_the_target_and_decays_with_the_error(env):
    env.robot = FakeBody(torch.tensor([[0.0, 0.0, 0.3], [0.0, 0.0, 0.4]]))
    fn = built(
        rewards.base_height_exp(target_height=0.3, sensitivity=0.01, entity=env.robot),
        env,
    )

    assert torch.allclose(fn(env), torch.tensor([1.0, math.exp(-1.0)]), atol=1e-6)


def test_base_height_exp_follows_the_height_command(env):
    class HeightCmd:
        command = torch.tensor([[0.2], [0.4]])

    env.robot = FakeBody(torch.tensor([[0.0, 0.0, 0.3], [0.0, 0.0, 0.3]]))
    fn = built(
        rewards.base_height_exp(
            height_command=HeightCmd(), sensitivity=0.01, entity=env.robot
        ),
        env,
    )

    assert torch.allclose(fn(env), torch.full((2,), math.exp(-1.0)), atol=1e-6)


"""
dof_similar_to_default
"""


class FakeActuatorManager:
    """One fake for every DOF accessor the reward functions read."""

    def __init__(
        self,
        pos=None,
        default_pos=None,
        vel=None,
        control_force=None,
        bias=None,
        dofs_names=None,
    ):
        self.dofs_names = dofs_names
        self._pos = pos
        self.default_dofs_pos = default_pos
        self.vel = vel
        self._control_force = control_force
        # `pos` is the simulator's truth; the encoders read it plus this
        self._bias = bias

    @property
    def num_dofs(self):
        for tensor in (self.vel, self._pos, self._control_force):
            if tensor is not None:
                return tensor.shape[-1]
        raise AssertionError("FakeActuatorManager was constructed with no tensors")

    def get_dofs_position(self, biased=True):
        if biased and self._bias is not None:
            return self._pos + self._bias
        return self._pos

    def get_dofs_velocity(self):
        return self.vel

    def get_dofs_control_force(self):
        return self._control_force


def test_dof_similar_to_default_sums_abs_offset_from_default(env):
    actuator = FakeActuatorManager(
        pos=torch.tensor([[0.5, -0.2]]), default_pos=torch.tensor([0.0, 0.0])
    )
    fn = built(rewards.dof_similar_to_default(actuator_manager=actuator), env)

    assert torch.allclose(fn(env), torch.tensor([0.7]))


def test_dof_similar_to_default_ignores_the_encoder_bias(env):
    """The joints are exactly at the default pose; only the encoders disagree. A reward
    that read the measurement would charge a constant penalty the policy cannot steer
    out of, because the bias is fixed for the whole run."""
    actuator = FakeActuatorManager(
        pos=torch.tensor([[0.0, 0.0]]),
        default_pos=torch.tensor([0.0, 0.0]),
        bias=torch.tensor([[0.1, -0.3]]),
    )
    fn = built(rewards.dof_similar_to_default(actuator_manager=actuator), env)

    assert torch.allclose(fn(env), torch.zeros(1))


@pytest.mark.parametrize(
    ("joint_names", "expected"),
    [
        ("waist_.*", 0.3),
        (["knee", "waist_yaw"], 0.5),
        (None, 0.7),
    ],
)
def test_dof_similar_to_default_can_be_limited_to_some_joints(
    env, joint_names, expected
):
    actuator = FakeActuatorManager(
        pos=torch.tensor([[1.1, 0.4, -0.2]]),
        default_pos=torch.tensor([[1.0, 0.0, 0.0]]),
        dofs_names=["waist_yaw", "knee", "waist_roll"],
    )
    fn = built(
        rewards.dof_similar_to_default(
            actuator_manager=actuator, joint_names=joint_names
        ),
        env,
    )

    assert torch.allclose(fn(env), torch.tensor([expected]))


def test_dof_similar_to_default_needs_a_joint_that_matches(env):
    actuator = FakeActuatorManager(dofs_names=["knee"])
    with pytest.raises(ValueError, match="waist"):
        built(
            rewards.dof_similar_to_default(
                actuator_manager=actuator, joint_names=["waist_.*"]
            ),
            env,
        )


def test_dof_similar_to_default_requires_a_manager(env):
    with pytest.raises(TypeError, match="actuator_manager"):
        rewards.dof_similar_to_default()


"""
lin_vel_z_l2 / lin_vel_xy_l2 / ang_vel_xy_l2 / flat_orientation_l2
"""


def test_lin_vel_z_l2_squares_the_z_component(env):
    fn = built(
        rewards.lin_vel_z_l2(entity=tilted_entity(env, vel=(0.0, 0.0, 0.4))), env
    )

    assert torch.allclose(fn(env), torch.tensor([0.16]))


def test_lin_vel_xy_l2_sums_the_squared_xy_components(env):
    fn = built(
        rewards.lin_vel_xy_l2(entity=tilted_entity(env, vel=(0.3, 0.4, 9.0))), env
    )

    assert torch.allclose(fn(env), torch.tensor([0.25]))


def test_ang_vel_xy_l2_sums_the_squared_xy_components(env):
    fn = built(
        rewards.ang_vel_xy_l2(entity=tilted_entity(env, ang=(0.3, 0.4, 9.0))), env
    )

    assert torch.allclose(fn(env), torch.tensor([0.25]))


def test_flat_orientation_l2_sums_the_squared_distance_from_level_gravity(env):
    """Pitched 30 degrees, gravity reads (sin 30, 0, -cos 30) instead of (0, 0, -1)."""
    pitch = math.radians(30)
    fn = built(rewards.flat_orientation_l2(entity=tilted_entity(env, pitch=pitch)), env)

    expected = math.sin(pitch) ** 2 + (1.0 - math.cos(pitch)) ** 2
    assert torch.allclose(fn(env), torch.tensor([expected]), atol=1e-6)


def test_flat_orientation_l2_penalizes_a_flipped_robot_the_most(env):
    """On its back, gravity is (0, 0, 1). Its x and y match level, but it's the worst tilt."""
    # Upside down in the first two envs, then on its nose in the rest
    roll = [math.pi, math.pi] + [0.0] * (env.num_envs - 2)
    pitch = [0.0, 0.0] + [math.pi / 2] * (env.num_envs - 2)
    entity = tilted_entity(env, roll=roll, pitch=pitch)

    fn = built(rewards.flat_orientation_l2(entity=entity), env)

    expected = torch.tensor([4.0, 4.0] + [2.0] * (env.num_envs - 2))
    assert torch.allclose(fn(env), expected, atol=1e-6)


def test_flat_orientation_l2_grows_steadily_with_the_angle_from_the_target(env):
    angles = [0.2 + 0.7 * i for i in range(env.num_envs)]
    fn = built(
        rewards.flat_orientation_l2(entity=tilted_entity(env, pitch=angles)), env
    )

    expected = torch.tensor([2.0 * (1.0 - math.cos(a)) for a in angles])
    assert torch.allclose(fn(env), expected, atol=1e-6)


class FakeTiltedEntity:
    """A rigid body pitched and yawed by a fixed amount, moving at a world velocity."""

    def __init__(
        self, num_envs, roll=0.0, pitch=0.0, yaw=0.0, vel=(0, 0, 0), ang=(0, 0, 0)
    ):
        # Each angle is either one value for every env, or one per env
        rpy = torch.stack(
            [
                torch.as_tensor(angle, dtype=torch.float32).expand(num_envs)
                for angle in (roll, pitch, yaw)
            ],
            dim=1,
        )
        self._quat = xyz_to_quat(rpy, rpy=True)
        self._vel = torch.tensor([vel] * num_envs, dtype=torch.float32)
        self._ang = torch.tensor([ang] * num_envs, dtype=torch.float32)

    def get_pos(self):
        return torch.zeros((self._quat.shape[0], 3))

    def get_quat(self):
        return self._quat

    def get_vel(self):
        return self._vel

    def get_ang(self):
        return self._ang


def tilted_entity(env, **kwargs):
    """A fake entity at the given orientation and world velocity, for every env."""
    return FakeTiltedEntity(env.num_envs, **kwargs)


def test_velocity_rewards_read_the_heading_frame_when_asked(env):
    """
    Rolled and pitched while moving and turning, the two frames disagree, so each
    reward reading a different value is what shows the frame param reached the rotation.
    """
    entity = tilted_entity(
        env, roll=0.3, pitch=-0.4, yaw=0.9, vel=(1.0, 0.5, 0.0), ang=(0.0, 0.0, 1.0)
    )

    def reward(fn_class, frame):
        return built(fn_class(entity=entity, frame=frame), env)(env)

    for fn_class in (
        rewards.lin_vel_z_l2,
        rewards.lin_vel_xy_l2,
        rewards.ang_vel_xy_l2,
    ):
        base, heading = reward(fn_class, "base"), reward(fn_class, "heading")
        assert not torch.allclose(base, heading), fn_class.__name__


def test_lin_vel_z_l2_in_the_heading_frame_ignores_a_pitched_robot_walking_forward(env):
    """
    Pitched 20 degrees nose-down and walking level, the base frame sees part of the
    forward speed as vertical. The heading frame doesn't.
    """
    yaw = math.radians(30)
    walk = (math.cos(yaw), math.sin(yaw), 0.0)
    entity = tilted_entity(env, pitch=math.radians(20), yaw=yaw, vel=walk)

    base = built(rewards.lin_vel_z_l2(entity=entity), env)(env)
    level = built(rewards.lin_vel_z_l2(entity=entity, frame="heading"), env)(env)

    assert torch.allclose(
        base, torch.full((env.num_envs,), math.sin(math.radians(20)) ** 2)
    )
    assert torch.allclose(level, torch.zeros(env.num_envs), atol=1e-6)


def test_lin_vel_tracking_in_the_heading_frame_meets_the_command_while_pitched(env):
    yaw = math.radians(-50)
    walk = (math.cos(yaw), math.sin(yaw), 0.0)
    entity = tilted_entity(env, pitch=math.radians(25), yaw=yaw, vel=walk)
    command = torch.tensor([[1.0, 0.0]] * env.num_envs)

    def tracking(frame):
        fn = rewards.command_tracking_lin_vel(
            command=command, sensitivity=0.25, entity=entity, frame=frame
        )
        return built(fn, env)(env)

    # The base frame reads only cos(25 degrees) of the forward speed
    base_error = (1.0 - math.cos(math.radians(25))) ** 2
    assert torch.allclose(
        tracking("base"), torch.full((env.num_envs,), math.exp(-base_error / 0.25))
    )
    assert torch.allclose(tracking("heading"), torch.ones(env.num_envs), atol=1e-5)


def test_ang_vel_rewards_in_the_heading_frame_see_a_pitched_turn_as_yaw(env):
    """Turning in place while pitched: the base frame splits it across x and z."""
    entity = tilted_entity(env, pitch=math.radians(30), ang=(0.0, 0.0, 1.0))

    wobble = built(rewards.ang_vel_xy_l2(entity=entity, frame="heading"), env)
    yaw = built(
        rewards.command_tracking_ang_vel(
            commanded_ang_vel=torch.ones(env.num_envs),
            sensitivity=0.25,
            entity=entity,
            frame="heading",
        ),
        env,
    )

    assert torch.allclose(wobble(env), torch.zeros(env.num_envs), atol=1e-6)
    assert torch.allclose(yaw(env), torch.ones(env.num_envs), atol=1e-5)
    base_wobble = built(rewards.ang_vel_xy_l2(entity=entity), env)(env)
    assert (base_wobble > 0.2).all()


def test_velocity_rewards_accept_the_heading_frame_with_a_bare_entity(env):
    yaw = math.radians(30)
    entity = FakeTiltedEntity(
        env.num_envs,
        pitch=math.radians(20),
        yaw=yaw,
        vel=(math.cos(yaw), math.sin(yaw), 0.0),
    )
    fn = built(rewards.lin_vel_z_l2(entity=entity, frame="heading"), env)

    assert torch.allclose(fn(env), torch.zeros(env.num_envs), atol=1e-6)


@pytest.mark.parametrize(
    "roll, pitch", [(0.0, 0.4), (0.3, 0.0), (-0.3, -0.5), (0.25, 0.6)]
)
def test_flat_orientation_l2_is_zero_at_the_target_tilt_whatever_the_yaw(
    env, roll, pitch
):
    entity = tilted_entity(env, roll=roll, pitch=pitch, yaw=1.2)

    on_target = built(
        rewards.flat_orientation_l2(
            entity=entity, attitude_command=attitude_command(env, pitch, roll)
        ),
        env,
    )
    flat = built(rewards.flat_orientation_l2(entity=entity), env)

    assert torch.allclose(on_target(env), torch.zeros(env.num_envs), atol=1e-6)
    assert (flat(env) > 0.05).all()


def test_flat_orientation_l2_follows_each_envs_command(env):
    entity = tilted_entity(env, pitch=0.4)
    cmd = attitude_command(env, 0.0, 0.0)
    fn = built(rewards.flat_orientation_l2(entity=entity, attitude_command=cmd), env)
    assert (fn(env) > 0.1).all()

    cmd._command[:2, 0] = 0.4

    penalty = fn(env)
    assert torch.allclose(penalty[:2], torch.zeros(2), atol=1e-6)
    assert (penalty[2:] > 0.1).all()


def attitude_command(env, pitch, roll):
    cmd = AttitudeCommandManager(
        env, range={"pitch": (pitch, pitch), "roll": (roll, roll)}
    )
    cmd.reset()
    return cmd


def test_flat_orientation_l2_reads_its_targets_from_an_attitude_command(env):
    entity = tilted_entity(env, roll=0.2, pitch=-0.3, yaw=0.5)
    on_target = built(
        rewards.flat_orientation_l2(
            entity=entity, attitude_command=attitude_command(env, -0.3, 0.2)
        ),
        env,
    )

    assert torch.allclose(on_target(env), torch.zeros(env.num_envs), atol=1e-6)


def test_command_tracking_attitude_is_one_on_target_and_decays_away_from_it(env):
    entity = tilted_entity(env, pitch=0.3)
    fn = built(
        rewards.command_tracking_attitude(
            entity=entity,
            attitude_command=attitude_command(env, 0.3, 0.0),
            sensitivity=0.05,
        ),
        env,
    )
    assert torch.allclose(fn(env), torch.ones(env.num_envs), atol=1e-6)

    cmd = fn.attitude_command
    assert cmd is not None
    cmd._command[:, 0] = 0.0  # now commanded level
    error = 2.0 * (1.0 - math.cos(0.3))
    assert torch.allclose(fn(env), torch.full((env.num_envs,), math.exp(-error / 0.05)))


def test_command_tracking_attitude_does_not_reward_a_flipped_robot(env):
    entity = tilted_entity(env, roll=math.pi)
    fn = built(
        rewards.command_tracking_attitude(
            entity=entity, attitude_command=attitude_command(env, 0.0, 0.0)
        ),
        env,
    )

    assert torch.allclose(fn(env), torch.zeros(env.num_envs), atol=1e-6)


def test_command_tracking_attitude_derives_its_sensitivity_from_the_command_range(env):
    env.robot = tilted_entity(env)
    cmd = AttitudeCommandManager(env, range={"pitch": (-0.3, 0.3), "roll": (0.0, 0.4)})
    fn = built(
        rewards.command_tracking_attitude(attitude_command=cmd, entity=env.robot), env
    )

    # The largest tilt the range allows is the norm of 0.3 and 0.4
    assert math.isclose(fn._get_sensitivity(), (0.5 * 0.5) ** 2)


@pytest.mark.parametrize(
    "attitude_range",
    [
        {"pitch": (0.0, 0.0), "roll": (0.0, 0.0)},
        {"pitch": (0.0, 0.01), "roll": (0.0, 0.0)},
        {"pitch": (-0.05, 0.05), "roll": (-0.05, 0.05)},
    ],
)
def test_command_tracking_attitude_sensitivity_has_a_floor_for_narrow_ranges(
    env, attitude_range
):
    """
    A curriculum that starts level and widens the range a little at a time shouldn't
    make the reward drop sharply at the first step.
    """
    env.robot = tilted_entity(env)
    cmd = AttitudeCommandManager(env, range=attitude_range)
    fn = built(
        rewards.command_tracking_attitude(attitude_command=cmd, entity=env.robot), env
    )

    assert math.isclose(fn._get_sensitivity(), (0.5 * 0.2) ** 2)


def test_command_tracking_attitude_tracks_level_without_a_command(env):
    entity = tilted_entity(env, pitch=0.1)
    fn = built(rewards.command_tracking_attitude(entity=entity), env)

    # 0.1 radians from level, against the floor sensitivity of 0.01
    error = 2.0 * (1.0 - math.cos(0.1))
    assert torch.allclose(fn(env), torch.full((env.num_envs,), math.exp(-error / 0.01)))


def test_command_tracking_attitude_uses_an_explicit_sensitivity_as_is(env):
    entity = tilted_entity(env, pitch=0.1)
    fn = built(
        rewards.command_tracking_attitude(
            entity=entity,
            attitude_command=attitude_command(env, 0.0, 0.0),
            sensitivity=0.5,
        ),
        env,
    )

    error = 2.0 * (1.0 - math.cos(0.1))
    assert torch.allclose(fn(env), torch.full((env.num_envs,), math.exp(-error / 0.5)))


"""
body_acceleration_exp
"""


def test_body_acceleration_exp_is_zero_penalty_on_the_first_call(env):
    entity = tilted_entity(env, vel=(1.0, 0.0, 0.0))
    fn = built(rewards.body_acceleration_exp(entity=entity), env)

    assert torch.allclose(fn(env), torch.tensor([0.0]))


def test_body_acceleration_exp_penalizes_the_change_since_the_last_call(env):
    entity = tilted_entity(env)
    fn = built(rewards.body_acceleration_exp(entity=entity, sensitivity=0.1), env)
    fn(env)  # first call establishes the zero-velocity baseline

    entity._vel = torch.tensor([[env.dt, 0.0, 0.0]])  # 1 m/s^2 over one step
    value = fn(env)

    # lin_acc norm = 1.0, ang_acc norm = 0.0 -> motion = 1.0
    assert torch.allclose(value, torch.tensor([1 - math.exp(-0.1)]), atol=1e-6)


def test_body_acceleration_exp_reset_clears_history(env):
    """A reset teleports the robot, and the velocity jump must not read as a jerk."""
    entity = tilted_entity(env)
    fn = built(rewards.body_acceleration_exp(entity=entity, sensitivity=0.1), env)
    fn(env)

    fn.reset(torch.tensor([0]))
    entity._vel = torch.full((env.num_envs, 3), 1.0)

    value = fn(env)
    assert torch.equal(value[:1], torch.zeros(1)), "reset env is masked again"
    assert torch.all(value[1:] > 0), "untouched envs keep their history"


"""
Action penalties
"""


def test_action_rate_l2_is_zero_with_no_last_actions(env):
    env.num_envs = 1
    env.actions = torch.tensor([[0.1, 0.2]])
    env.last_actions = None
    fn = built(rewards.action_rate_l2(), env)

    assert torch.equal(fn(env), torch.zeros(1))


def test_action_rate_l2_sums_the_squared_change_from_the_last_step(env):
    env.actions = torch.tensor([[0.5, 0.2]])
    env.last_actions = torch.tensor([[0.3, 0.2]])
    fn = built(rewards.action_rate_l2(), env)

    assert torch.allclose(fn(env), torch.tensor([0.04]))


def test_action_acceleration_masks_until_two_steps_of_history(env):
    env.actions = torch.zeros((env.num_envs, 3))
    fn = built(rewards.action_acceleration_l2(), env)

    # A smooth ramp: zero acceleration, but the first two steps are masked anyway.
    assert torch.equal(fn(env), torch.zeros(env.num_envs))
    env.actions = torch.full((env.num_envs, 3), 0.1)
    assert torch.equal(fn(env), torch.zeros(env.num_envs))


def test_action_acceleration_penalises_direction_reversal(env):
    fn = built(rewards.action_acceleration_l2(), env)

    for actions in ([0.5] * 3, [0.8] * 3, [0.5] * 3):
        env.actions = torch.tensor([actions] * env.num_envs)
        value = fn(env)

    # acc = 0.5 - 2(0.8) + 0.5 = -0.6 per dim, summed over 3 dims
    assert torch.allclose(value, torch.full((env.num_envs,), 3 * 0.36), atol=1e-6)


def test_action_acceleration_reset_clears_history(env):
    fn = built(rewards.action_acceleration_l2(), env)

    for actions in ([0.5] * 3, [0.8] * 3):
        env.actions = torch.tensor([actions] * env.num_envs)
        fn(env)

    fn.reset(torch.tensor([0, 1]))

    env.actions = torch.tensor([[0.5] * 3] * env.num_envs)
    value = fn(env)
    assert torch.equal(value[:2], torch.zeros(2)), "reset envs are masked again"
    assert torch.all(value[2:] > 0), "untouched envs keep their history"


def test_dof_torque_l2_sums_the_squared_control_force(env):
    actuator = FakeActuatorManager(control_force=torch.tensor([[3.0, 4.0]]))
    fn = built(rewards.dof_torque_l2(actuator_manager=actuator), env)

    assert torch.allclose(fn(env), torch.tensor([25.0]))


def test_dof_torque_l2_accepts_an_action_manager_instead(env):
    action_mgr = FakeActuatorManager(control_force=torch.tensor([[3.0, -4.0]]))
    fn = built(rewards.dof_torque_l2(action_manager=action_mgr), env)

    assert torch.allclose(fn(env), torch.tensor([25.0]))


def test_dof_torque_l2_requires_a_manager_at_build_time(env):
    fn = rewards.dof_torque_l2()
    fn.context(env)
    with pytest.raises(AssertionError, match="actuator_manager or action_manager"):
        fn.safe_build()


def test_dof_torque_l2_sums_the_squared_excess_over_the_threshold(env):
    actuator = FakeActuatorManager(control_force=torch.tensor([[8.0, -9.0, 1.0]]))
    fn = built(rewards.dof_torque_l2(actuator_manager=actuator, threshold=6.0), env)

    # excess in either direction: 2.0, 3.0, 0.0 -> 4.0 + 9.0
    assert torch.allclose(fn(env), torch.tensor([13.0]))


def test_dof_acc_l2_is_zero_on_the_first_call(env):
    """There's no previous velocity to difference the first step against."""
    actuator = FakeActuatorManager(vel=torch.ones((env.num_envs, 2)))
    fn = built(rewards.dof_acc_l2(actuator_manager=actuator), env)

    assert torch.equal(fn(env), torch.zeros(env.num_envs))


def test_dof_acc_l2_sums_the_squared_finite_difference_acceleration(env):
    actuator = FakeActuatorManager(vel=torch.zeros((env.num_envs, 2)))
    fn = built(rewards.dof_acc_l2(actuator_manager=actuator), env)
    fn(env)  # first call establishes the zero-velocity baseline

    # 1 rad/s^2 on each of two joints over one step
    actuator.vel = torch.full((env.num_envs, 2), env.dt)

    assert torch.allclose(fn(env), torch.full((env.num_envs,), 2.0), atol=1e-5)


def test_dof_acc_l2_is_zero_for_a_constant_velocity(env):
    actuator = FakeActuatorManager(vel=torch.full((env.num_envs, 2), 3.0))
    fn = built(rewards.dof_acc_l2(actuator_manager=actuator), env)

    fn(env)
    assert torch.allclose(fn(env), torch.zeros(env.num_envs))


def test_dof_acc_l2_reset_clears_history(env):
    actuator = FakeActuatorManager(vel=torch.zeros((env.num_envs, 2)))
    fn = built(rewards.dof_acc_l2(actuator_manager=actuator), env)
    fn(env)

    fn.reset(torch.tensor([0]))
    actuator.vel = torch.full((env.num_envs, 2), env.dt)

    value = fn(env)
    assert torch.equal(value[:1], torch.zeros(1)), "reset env is masked again"
    assert torch.all(value[1:] > 0), "untouched envs keep their history"


def test_dof_acc_l2_masks_an_inf_velocity_to_zero_not_nan(env):
    """A solver blowup on a masked step must not leak NaN into the reward buffer."""
    actuator = FakeActuatorManager(vel=torch.full((env.num_envs, 2), math.inf))
    fn = built(rewards.dof_acc_l2(actuator_manager=actuator), env)

    assert torch.equal(fn(env), torch.zeros(env.num_envs))


def test_dof_acc_l2_accepts_an_action_manager_instead(env):
    action_mgr = FakeActuatorManager(vel=torch.zeros((env.num_envs, 2)))
    fn = built(rewards.dof_acc_l2(action_manager=action_mgr), env)
    fn(env)

    action_mgr.vel = torch.full((env.num_envs, 2), env.dt)

    assert torch.allclose(fn(env), torch.full((env.num_envs,), 2.0), atol=1e-5)


def test_dof_acc_l2_requires_a_manager_at_build_time(env):
    fn = rewards.dof_acc_l2()
    fn.context(env)
    with pytest.raises(AssertionError, match="actuator_manager or action_manager"):
        fn.safe_build()


def test_dof_velocity_l2_sums_the_squared_dof_velocity(env):
    action_mgr = FakeActuatorManager(vel=torch.tensor([[1.0, 2.0]]))
    fn = built(rewards.dof_velocity_l2(action_manager=action_mgr), env)

    assert torch.allclose(fn(env), torch.tensor([5.0]))


def test_dof_velocity_l2_accepts_an_actuator_manager_instead(env):
    actuator = FakeActuatorManager(vel=torch.tensor([[1.0, -2.0]]))
    fn = built(rewards.dof_velocity_l2(actuator_manager=actuator), env)

    assert torch.allclose(fn(env), torch.tensor([5.0]))


def test_dof_velocity_l2_requires_a_manager_at_build_time(env):
    fn = rewards.dof_velocity_l2()
    fn.context(env)
    with pytest.raises(AssertionError, match="actuator_manager or action_manager"):
        fn.safe_build()


def test_dof_velocity_l2_is_zero_within_the_threshold(env):
    actuator = FakeActuatorManager(vel=torch.tensor([[5.0, -5.0]]))
    fn = built(rewards.dof_velocity_l2(actuator_manager=actuator, threshold=6.0), env)

    assert torch.equal(fn(env), torch.tensor([0.0]))


def test_dof_velocity_l2_sums_the_squared_excess_over_the_threshold(env):
    actuator = FakeActuatorManager(vel=torch.tensor([[8.0, -9.0, 1.0]]))
    fn = built(rewards.dof_velocity_l2(actuator_manager=actuator, threshold=6.0), env)

    # excess in either direction: 2.0, 3.0, 0.0 -> 4.0 + 9.0
    assert torch.allclose(fn(env), torch.tensor([13.0]))


"""
Velocity Command Rewards
"""


def test_lin_vel_tracking_is_one_when_command_is_met(env):
    entity = tilted_entity(env, vel=(1.0, 0.0, 0.0))
    fn = built(
        rewards.command_tracking_lin_vel(
            vel_cmd_manager=FakeVelCmd(torch.tensor([[1.0, 0.0, 0.0]])),
            entity=entity,
        ),
        env,
    )

    assert torch.allclose(fn(env), torch.tensor([1.0]), atol=1e-6)


def test_lin_vel_tracking_decays_with_error(env):
    entity = tilted_entity(env, vel=(0.5, 0.0, 0.0))
    fn = built(
        rewards.command_tracking_lin_vel(
            vel_cmd_manager=FakeVelCmd(torch.tensor([[1.0, 0.0, 0.0]])),
            entity=entity,
            sensitivity=0.25,
        ),
        env,
    )

    # error = 0.25, exp(-0.25 / 0.25) = exp(-1)
    assert torch.allclose(fn(env), torch.tensor([0.36787944]), atol=1e-6)


def test_lin_vel_sensitivity_is_param_adjustable(env):
    entity = tilted_entity(env, vel=(0.5, 0.0, 0.0))
    fn = built(
        rewards.command_tracking_lin_vel(
            vel_cmd_manager=FakeVelCmd(torch.tensor([[1.0, 0.0, 0.0]])),
            entity=entity,
            sensitivity=0.25,
        ),
        env,
    )

    fn.sensitivity = 0.5  # error 0.25 -> exp(-0.5)

    assert torch.allclose(fn(env), torch.tensor([0.60653066]), atol=1e-6)


def test_ang_vel_tracking_decays_with_error(env):
    entity = tilted_entity(env, ang=(0.0, 0.0, 0.5))
    fn = built(
        rewards.command_tracking_ang_vel(
            vel_cmd_manager=FakeVelCmd(torch.tensor([[0.0, 0.0, 1.0]])),
            entity=entity,
            sensitivity=0.25,
        ),
        env,
    )

    # error = 0.25, exp(-0.25 / 0.25) = exp(-1)
    assert torch.allclose(fn(env), torch.tensor([0.36787944]), atol=1e-6)


def test_lin_vel_sensitivity_is_derived_from_the_command_range(env):
    """Without `sensitivity`, half the max commanded speed is the 1/e error."""
    entity = tilted_entity(env, vel=(0.05, 0.0, 0.0))
    vel_cmd = FakeVelCmd(
        torch.tensor([[0.1, 0.0, 0.0]]),
        range={
            "lin_vel_x": (-0.1, 0.1),
            "lin_vel_y": (0.0, 0.0),
            "ang_vel_z": (-0.5, 0.5),
        },
    )
    fn = built(
        rewards.command_tracking_lin_vel(vel_cmd_manager=vel_cmd, entity=entity),
        env,
    )

    # sensitivity = (0.5 * 0.1)^2 = 0.0025; error = 0.05^2 = 0.0025 -> exp(-1)
    assert torch.allclose(fn(env), torch.tensor([0.36787944]), atol=1e-6)


def test_lin_vel_derived_sensitivity_uses_the_diagonal_max_speed(env):
    """The 1/e error is half the fastest commanded speed, including diagonal commands."""
    entity = tilted_entity(env, vel=(0.15, 0.2, 0.0))
    vel_cmd = FakeVelCmd(
        torch.tensor([[0.3, 0.4, 0.0]]),
        range={
            "lin_vel_x": (-0.3, 0.3),
            "lin_vel_y": (-0.4, 0.4),
            "ang_vel_z": (0.0, 0.0),
        },
    )
    fn = built(
        rewards.command_tracking_lin_vel(vel_cmd_manager=vel_cmd, entity=entity),
        env,
    )

    # max speed = hypot(0.3, 0.4) = 0.5 -> sensitivity = (0.5 * 0.5)^2 = 0.0625
    # error = 0.15^2 + 0.2^2 = 0.0625 -> exp(-1)
    assert torch.allclose(fn(env), torch.tensor([0.36787944]), atol=1e-6)


def test_derived_sensitivity_follows_a_range_change(env):
    """A curriculum widening the command range loosens the reward on the next call."""
    entity = tilted_entity(env, vel=(0.05, 0.0, 0.0))
    vel_cmd = FakeVelCmd(
        torch.tensor([[0.1, 0.0, 0.0]]),
        range={
            "lin_vel_x": (-0.1, 0.1),
            "lin_vel_y": (0.0, 0.0),
            "ang_vel_z": (-0.5, 0.5),
        },
    )
    fn = built(
        rewards.command_tracking_lin_vel(vel_cmd_manager=vel_cmd, entity=entity),
        env,
    )
    assert torch.allclose(fn(env), torch.tensor([0.36787944]), atol=1e-6)

    # sensitivity -> 0.01, same error -> exp(-0.25)
    vel_cmd.range["lin_vel_x"] = (-0.2, 0.2)
    assert torch.allclose(fn(env), torch.tensor([0.77880078]), atol=1e-6)


def test_ang_vel_sensitivity_is_derived_from_the_command_range(env):
    entity = tilted_entity(env, ang=(0.0, 0.0, 0.25))
    vel_cmd = FakeVelCmd(
        torch.tensor([[0.0, 0.0, 0.5]]),
        range={
            "lin_vel_x": (-0.1, 0.1),
            "lin_vel_y": (0.0, 0.0),
            "ang_vel_z": (-0.5, 0.5),
        },
    )
    fn = built(
        rewards.command_tracking_ang_vel(vel_cmd_manager=vel_cmd, entity=entity),
        env,
    )

    # sensitivity = (0.5 * 0.5)^2 = 0.0625; error = 0.25^2 = 0.0625 -> exp(-1)
    assert torch.allclose(fn(env), torch.tensor([0.36787944]), atol=1e-6)


def test_sensitivity_falls_back_to_default_without_a_command_manager(env):
    entity = tilted_entity(env, vel=(0.5, 0.0, 0.0))
    fn = built(
        rewards.command_tracking_lin_vel(
            command=torch.tensor([[1.0, 0.0]]), entity=entity
        ),
        env,
    )

    # error = 0.25, default sensitivity 0.25 -> exp(-1)
    assert torch.allclose(fn(env), torch.tensor([0.36787944]), atol=1e-6)


def test_sensitivity_falls_back_to_default_for_a_zero_range(env):
    entity = tilted_entity(env, ang=(0.0, 0.0, 0.5))
    vel_cmd = FakeVelCmd(
        torch.tensor([[0.0, 0.0, 0.0]]),
        range={
            "lin_vel_x": (-1.0, 1.0),
            "lin_vel_y": (-1.0, 1.0),
            "ang_vel_z": (0.0, 0.0),
        },
    )
    fn = built(
        rewards.command_tracking_ang_vel(vel_cmd_manager=vel_cmd, entity=entity),
        env,
    )

    # error = 0.25, default sensitivity 0.25 -> exp(-1), no division by zero
    assert torch.allclose(fn(env), torch.tensor([0.36787944]), atol=1e-6)


@pytest.mark.parametrize(
    "factory",
    [rewards.command_tracking_lin_vel, rewards.command_tracking_ang_vel],
)
def test_command_tracking_requires_a_command_source(env, factory):
    """The missing-command-source assertion fires at build time, not on the first step."""
    fn = factory()
    fn.context(env)
    with pytest.raises(AssertionError):
        fn.safe_build()


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_stopped_joint_deviation_penalizes_only_below_command_threshold(env):
    actuator = FakeActuatorManager(
        pos=torch.tensor([[0.5, -0.2], [0.5, -0.2]]),
        default_pos=torch.tensor([0.0, 0.0]),
    )
    vel_cmd = FakeVelCmd(torch.tensor([[0.01, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    fn = built(
        rewards.stopped_joint_deviation_l1(
            actuator_manager=actuator, vel_cmd_manager=vel_cmd, command_threshold=0.06
        ),
        env,
    )

    # env 0's command is below threshold (penalized); env 1's is above (masked to zero)
    assert torch.allclose(fn(env), torch.tensor([0.7, 0.0]))


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_stopped_joint_deviation_requires_a_manager_at_build_time(env):
    fn = rewards.stopped_joint_deviation_l1(
        vel_cmd_manager=FakeVelCmd(torch.zeros((1, 3)))
    )
    fn.context(env)
    with pytest.raises(AssertionError, match="actuator_manager or action_manager"):
        fn.safe_build()


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_stand_still_joint_deviation_is_a_deprecated_alias(env):
    actuator = FakeActuatorManager(
        pos=torch.tensor([[0.5, -0.2]]),
        default_pos=torch.tensor([0.0, 0.0]),
    )
    vel_cmd = FakeVelCmd(torch.tensor([[0.01, 0.0, 0.0]]))
    with pytest.deprecated_call():
        fn = rewards.stand_still_joint_deviation_l1(
            actuator_manager=actuator, vel_cmd_manager=vel_cmd
        )
    assert isinstance(fn, rewards.stopped_joint_deviation_l1)
    built(fn, env)
    assert torch.allclose(fn(env), torch.tensor([0.7]))


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_stopped_dof_velocity_penalizes_only_when_the_command_is_stopped(env):
    actuator = FakeActuatorManager(
        vel=torch.tensor([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]])
    )

    # env 0: fully stopped, env 1: linear command, env 2: angular-only command
    vel_cmd = FakeVelCmd(
        torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.2]])
    )
    fn = built(
        rewards.stopped_dof_velocity_l2(
            vel_cmd_manager=vel_cmd, actuator_manager=actuator
        ),
        env,
    )

    assert torch.allclose(fn(env), torch.tensor([5.0, 0.0, 0.0]))


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_stopped_dof_velocity_requires_an_actuator_manager(env):
    with pytest.raises(TypeError, match="actuator_manager"):
        rewards.stopped_dof_velocity_l2(vel_cmd_manager=FakeVelCmd(torch.zeros((1, 3))))


@pytest.mark.parametrize(
    "factory",
    [rewards.stopped_joint_deviation_l1, rewards.stopped_dof_velocity_l2],
)
def test_stopped_rewards_are_deprecated(factory):
    with pytest.deprecated_call():
        factory(
            vel_cmd_manager=FakeVelCmd(torch.zeros((1, 3))),
            actuator_manager=FakeActuatorManager(vel=torch.zeros((1, 2))),
        )


class FakeAirTimeContactManager:
    def __init__(self, made_contact, last_air_time):
        self.made_contact = made_contact
        self.last_air_time = last_air_time

    def has_made_contact(self, dt):
        return self.made_contact


def test_feet_air_time_vel_cmd_manager_is_deprecated_but_still_gates(env):
    contact = FakeAirTimeContactManager(
        made_contact=torch.tensor([[True], [True]]),
        last_air_time=torch.tensor([[0.5], [0.5]]),
    )
    vel_cmd = FakeVelCmd(torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    with pytest.deprecated_call():
        fn = rewards.feet_air_time(
            contact_manager=contact, time_threshold=0.2, vel_cmd_manager=vel_cmd
        )
    built(fn, env)

    assert torch.allclose(fn(env), torch.tensor([0.3, 0.0]))


def test_feet_air_time_without_vel_cmd_manager_does_not_warn(env, recwarn):
    contact = FakeAirTimeContactManager(
        made_contact=torch.tensor([[True]]), last_air_time=torch.tensor([[0.5]])
    )
    fn = built(rewards.feet_air_time(contact_manager=contact, time_threshold=0.2), env)

    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]
    assert torch.allclose(fn(env), torch.tensor([0.3]))


"""
Pose Command Rewards
"""


class FakePoseCmd:
    def __init__(
        self,
        distance,
        range=None,
        goal_reached_threshold=0.15,
        heading_error=None,
        bearing_error=None,
    ):
        self.distance_to_goal = distance
        self.bearing_error = (
            bearing_error if bearing_error is not None else torch.zeros_like(distance)
        )
        self.range = range or {
            "x": (-2.0, 2.0),
            "y": (-2.0, 2.0),
            "heading": (-math.pi, math.pi),
        }
        self.goal_reached_threshold = goal_reached_threshold
        self.heading_error = (
            heading_error if heading_error is not None else torch.zeros_like(distance)
        )
        self.resampled_last_step = torch.zeros(distance.shape, dtype=torch.bool)

    @property
    def goal_reached(self):
        return self.distance_to_goal < self.goal_reached_threshold


def test_reached_goal_uses_the_managers_threshold(env):
    cmd = FakePoseCmd(torch.tensor([0.1, 0.2]), goal_reached_threshold=0.15)
    fn = built(rewards.reached_goal(pose_cmd_manager=cmd), env)

    assert torch.allclose(fn(env), torch.tensor([1.0, 0.0]))


def test_reached_goal_threshold_can_be_overridden(env):
    cmd = FakePoseCmd(torch.tensor([0.1, 0.2]), goal_reached_threshold=0.15)
    fn = built(rewards.reached_goal(pose_cmd_manager=cmd, threshold=0.25), env)

    assert torch.allclose(fn(env), torch.tensor([1.0, 1.0]))


def test_heading_progress_is_zero_on_the_first_step(env):
    """There's no previous heading error to compare the first step against."""
    env.num_envs = 1
    cmd = FakePoseCmd(torch.tensor([2.0]), heading_error=torch.tensor([1.0]))
    fn = built(rewards.heading_progress(pose_cmd_manager=cmd), env)

    assert torch.allclose(fn(env), torch.tensor([0.0]))


def test_heading_progress_rewards_turning_toward_the_goal_heading(env):
    env.num_envs = 1
    cmd = FakePoseCmd(torch.tensor([2.0]), heading_error=torch.tensor([1.0]))
    fn = built(rewards.heading_progress(pose_cmd_manager=cmd), env)

    fn(env)  # first step establishes the previous heading error
    cmd.heading_error = torch.tensor([0.98])  # 0.02 rad closer over a 0.02s step

    assert torch.allclose(fn(env), torch.tensor([1.0]), atol=1e-5)


def test_heading_progress_penalizes_turning_away(env):
    env.num_envs = 1
    cmd = FakePoseCmd(torch.tensor([2.0]), heading_error=torch.tensor([1.0]))
    fn = built(rewards.heading_progress(pose_cmd_manager=cmd), env)

    fn(env)
    cmd.heading_error = torch.tensor([1.02])

    assert torch.allclose(fn(env), torch.tensor([-1.0]), atol=1e-5)


def test_heading_progress_measures_the_gap_either_side_of_the_goal_heading(env):
    """Turning from 1 rad to the left to 0.98 rad to the right is not progress."""
    env.num_envs = 1
    cmd = FakePoseCmd(torch.tensor([2.0]), heading_error=torch.tensor([1.0]))
    fn = built(rewards.heading_progress(pose_cmd_manager=cmd), env)

    fn(env)
    cmd.heading_error = torch.tensor([-0.98])

    # The gap closed by 0.02 rad, regardless of which side it is now on
    assert torch.allclose(fn(env), torch.tensor([1.0]), atol=1e-5)


def test_heading_progress_pays_nothing_for_standing_still(env):
    """The whole point of a progress reward: holding a pose earns nothing."""
    env.num_envs = 1
    cmd = FakePoseCmd(torch.tensor([0.0]), heading_error=torch.tensor([0.0]))
    fn = built(rewards.heading_progress(pose_cmd_manager=cmd), env)

    fn(env)
    for _ in range(5):
        assert torch.allclose(fn(env), torch.tensor([0.0]))


def test_heading_progress_tracks_the_bearing_when_far_from_the_goal(env):
    """With lines_up_within set, a distant robot is paid for pointing at the goal."""
    env.num_envs = 1
    cmd = FakePoseCmd(
        torch.tensor([5.0]),
        heading_error=torch.tensor([0.0]),
        bearing_error=torch.tensor([1.0]),
    )
    fn = built(rewards.heading_progress(pose_cmd_manager=cmd, lines_up_within=0.5), env)

    fn(env)
    cmd.bearing_error = torch.tensor([0.98])  # turned toward the goal

    assert torch.allclose(fn(env), torch.tensor([1.0]), atol=1e-5)


def test_heading_progress_ignores_the_goal_heading_when_far_away(env):
    """Chasing the goal heading from across the map would mean driving sideways."""
    env.num_envs = 1
    cmd = FakePoseCmd(
        torch.tensor([5.0]),
        heading_error=torch.tensor([1.0]),
        bearing_error=torch.tensor([0.0]),
    )
    fn = built(rewards.heading_progress(pose_cmd_manager=cmd, lines_up_within=0.5), env)

    fn(env)
    cmd.heading_error = torch.tensor([0.5])  # lined up with the goal heading

    assert torch.allclose(fn(env), torch.tensor([0.0]), atol=1e-3)


def test_heading_progress_tracks_the_goal_heading_once_at_the_goal(env):
    env.num_envs = 1
    cmd = FakePoseCmd(
        torch.tensor([0.0]),
        heading_error=torch.tensor([1.0]),
        bearing_error=torch.tensor([0.0]),
    )
    fn = built(rewards.heading_progress(pose_cmd_manager=cmd, lines_up_within=0.5), env)

    fn(env)
    cmd.heading_error = torch.tensor([0.98])

    assert torch.allclose(fn(env), torch.tensor([1.0]), atol=1e-5)


def test_heading_progress_without_lines_up_within_always_tracks_the_goal_heading(env):
    env.num_envs = 1
    cmd = FakePoseCmd(
        torch.tensor([5.0]),
        heading_error=torch.tensor([1.0]),
        bearing_error=torch.tensor([0.0]),
    )
    fn = built(rewards.heading_progress(pose_cmd_manager=cmd), env)

    fn(env)
    cmd.heading_error = torch.tensor([0.98])

    assert torch.allclose(fn(env), torch.tensor([1.0]), atol=1e-5)


def test_heading_progress_skips_the_step_the_goal_was_resampled(env):
    """A new goal means a new heading, so the jump in error isn't the robot's doing."""
    env.num_envs = 1
    cmd = FakePoseCmd(torch.tensor([2.0]), heading_error=torch.tensor([0.1]))
    fn = built(rewards.heading_progress(pose_cmd_manager=cmd), env)

    fn(env)
    cmd.heading_error = torch.tensor([3.0])
    cmd.resampled_last_step = torch.tensor([True])

    assert torch.allclose(fn(env), torch.tensor([0.0]))


def test_position_progress_is_zero_on_the_first_step(env):
    """There's no previous distance to compare the first step against."""
    env.num_envs = 1
    cmd = FakePoseCmd(torch.tensor([2.0]))
    fn = built(rewards.position_progress(pose_cmd_manager=cmd), env)

    assert torch.allclose(fn(env), torch.tensor([0.0]))


def test_position_progress_rewards_closing_the_distance(env):
    env.num_envs = 1
    cmd = FakePoseCmd(torch.tensor([2.0]))
    fn = built(rewards.position_progress(pose_cmd_manager=cmd), env)

    fn(env)  # first step establishes the previous distance
    cmd.distance_to_goal = torch.tensor([1.98])  # 0.02m closer over a 0.02s step

    assert torch.allclose(fn(env), torch.tensor([1.0]), atol=1e-5)


def test_position_progress_penalizes_moving_away(env):
    env.num_envs = 1
    cmd = FakePoseCmd(torch.tensor([2.0]))
    fn = built(rewards.position_progress(pose_cmd_manager=cmd), env)

    fn(env)
    cmd.distance_to_goal = torch.tensor([2.02])

    assert torch.allclose(fn(env), torch.tensor([-1.0]), atol=1e-5)


def test_position_progress_skips_the_step_the_goal_was_resampled(env):
    """The distance jumps when the goal moves -- that isn't progress the robot made."""
    env.num_envs = 1
    cmd = FakePoseCmd(torch.tensor([0.1]))
    fn = built(rewards.position_progress(pose_cmd_manager=cmd), env)

    fn(env)  # robot is at its goal
    cmd.distance_to_goal = torch.tensor([3.0])  # a new, far goal was sampled
    cmd.resampled_last_step = torch.tensor([True])

    assert torch.allclose(fn(env), torch.tensor([0.0]))


def test_position_progress_resumes_after_a_resampled_step(env):
    env.num_envs = 1
    cmd = FakePoseCmd(torch.tensor([0.1]))
    fn = built(rewards.position_progress(pose_cmd_manager=cmd), env)

    fn(env)
    cmd.distance_to_goal = torch.tensor([3.0])
    cmd.resampled_last_step = torch.tensor([True])
    fn(env)

    cmd.resampled_last_step = torch.tensor([False])
    cmd.distance_to_goal = torch.tensor([2.98])

    assert torch.allclose(fn(env), torch.tensor([1.0]), atol=1e-5)


def test_position_progress_is_zero_on_the_step_after_a_reset(env):
    env.num_envs = 1
    cmd = FakePoseCmd(torch.tensor([2.0]))
    fn = built(rewards.position_progress(pose_cmd_manager=cmd), env)

    fn(env)
    fn.reset(torch.tensor([0]))
    cmd.distance_to_goal = torch.tensor([1.0])  # the robot teleported back to its start

    assert torch.allclose(fn(env), torch.tensor([0.0]))


"""
Contacts
"""


def test_has_contact_rewards_envs_with_enough_contacts(env):
    contacts = torch.tensor(
        [
            [[3.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        ]
    )
    fn = built(
        rewards.has_contact(
            contact_manager=FakeContactManager(contacts), threshold=1.0, min_contacts=2
        ),
        env,
    )

    assert torch.equal(fn(env), torch.tensor([1.0, 0.0]))


def test_contact_fraction_is_the_share_of_links_in_contact(env):
    contacts = torch.tensor(
        [
            [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
            [[3.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        ]
    )
    fn = built(
        rewards.contact_fraction(
            contact_manager=FakeContactManager(contacts), threshold=1.0
        ),
        env,
    )

    # A 0.5 N touch is under the threshold, so env 0 has 2 of 4 links in contact
    assert torch.allclose(fn(env), torch.tensor([0.5, 1.0, 0.0]))


def test_contact_force_sums_the_over_threshold_violation(env):
    contacts = torch.tensor([[[3.0, 0.0, 0.0], [0.1, 0.0, 0.0]]])
    fn = built(
        rewards.contact_force(
            contact_manager=FakeContactManager(contacts), threshold=1.0
        ),
        env,
    )

    # norms: 3.0, 0.1 -> violations (clipped at 0): 2.0, 0.0 -> sum 2.0
    assert torch.allclose(fn(env), torch.tensor([2.0]))


class FakeGaitContactManager:
    def __init__(
        self,
        made_contact=None,
        last_air_time=None,
        broke_contact=None,
        last_contact_time=None,
        contacts=None,
        local_link_ids=None,
    ):
        self._made_contact = made_contact
        self.last_air_time = last_air_time
        self._broke_contact = broke_contact
        self.last_contact_time = last_contact_time
        self.contacts = contacts
        self.local_link_ids = local_link_ids

    def has_made_contact(self, dt):
        return self._made_contact

    def has_broken_contact(self, dt):
        return self._broke_contact


def test_feet_air_time_rewards_long_swings_above_threshold(env):
    mgr = FakeGaitContactManager(
        made_contact=torch.tensor([[True, False]]),
        last_air_time=torch.tensor([[0.5, 0.5]]),
    )
    fn = built(rewards.feet_air_time(contact_manager=mgr, time_threshold=0.2), env)

    # only the foot that just made contact counts: 0.5 - 0.2 = 0.3
    assert torch.allclose(fn(env), torch.tensor([0.3]))


def test_feet_air_time_clamps_to_the_max_threshold(env):
    mgr = FakeGaitContactManager(
        made_contact=torch.tensor([[True]]),
        last_air_time=torch.tensor([[2.0]]),
    )
    fn = built(
        rewards.feet_air_time(
            contact_manager=mgr, time_threshold=0.2, time_threshold_max=0.5
        ),
        env,
    )

    # (2.0 - 0.2) clamped to (0.5 - 0.2) = 0.3
    assert torch.allclose(fn(env), torch.tensor([0.3]))


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_feet_air_time_is_zeroed_when_command_is_near_zero(env):
    mgr = FakeGaitContactManager(
        made_contact=torch.tensor([[True]]),
        last_air_time=torch.tensor([[0.5]]),
    )
    vel_cmd = FakeVelCmd(torch.tensor([[0.01, 0.0, 0.0]]))
    fn = built(
        rewards.feet_air_time(
            contact_manager=mgr, time_threshold=0.2, vel_cmd_manager=vel_cmd
        ),
        env,
    )

    assert torch.allclose(fn(env), torch.tensor([0.0]))


def test_feet_ground_time_penalizes_stances_shorter_than_threshold(env):
    mgr = FakeGaitContactManager(
        broke_contact=torch.tensor([[True, True]]),
        last_contact_time=torch.tensor([[0.1, 0.5]]),
    )
    fn = built(rewards.feet_ground_time(contact_manager=mgr, time_threshold=0.3), env)

    # foot 1: (0.3 - 0.1) = 0.2 penalty; foot 2's stance was long enough -> 0
    assert torch.allclose(fn(env), torch.tensor([0.2]))


def test_feet_ground_time_ignores_feet_that_have_not_lifted(env):
    mgr = FakeGaitContactManager(
        broke_contact=torch.tensor([[False]]),
        last_contact_time=torch.tensor([[0.05]]),
    )
    fn = built(rewards.feet_ground_time(contact_manager=mgr, time_threshold=0.3), env)

    assert torch.allclose(fn(env), torch.tensor([0.0]))


def test_feet_slide_penalizes_moving_feet_that_are_in_contact(env):
    contacts = torch.tensor(
        [[[3.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]
    )  # foot0 in contact, foot1 not
    mgr = FakeGaitContactManager(contacts=contacts, local_link_ids=[0, 1])

    class FakeRobotLinks:
        def get_links_vel(self, links_idx_local):
            assert links_idx_local == [0, 1]
            return torch.tensor([[[0.3, 0.4, 0.0], [9.0, 9.0, 0.0]]])

    env.robot = FakeRobotLinks()
    fn = built(rewards.feet_slide(contact_manager=mgr, entity=env.robot), env)

    # only foot0 is in contact: norm([0.3, 0.4, 0.0]) = 0.5
    assert torch.allclose(fn(env), torch.tensor([0.5]))


"""
Passing an MdpFn subclass uninstantiated
"""


def test_mdp_fn_class_passed_uninstantiated_raises_a_clear_error(env):
    with pytest.raises(
        TypeError, match="base_height must be constructed, not passed as a class"
    ):
        ConfigItem({"fn": rewards.base_height, "params": {"target_height": 0.3}}, env)


"""
keep_clear
"""


def test_keep_clear_is_zero_beyond_the_clearance(env):
    env.num_envs = 1
    env.robot = FakeBody(torch.tensor([[0.0, 0.0, 0.0]]))
    fn = built(
        rewards.keep_clear(
            entities=[FakeBody(torch.tensor([[5.0, 0.0, 0.0]]))],
            clearance=0.5,
            entity=env.robot,
        ),
        env,
    )

    assert torch.allclose(fn(env), torch.tensor([0.0]))


def test_keep_clear_grows_as_the_obstacle_is_approached(env):
    env.num_envs = 1
    env.robot = FakeBody(torch.tensor([[0.0, 0.0, 0.0]]))
    obstacle = FakeBody(torch.tensor([[0.25, 0.0, 0.0]]))
    fn = built(
        rewards.keep_clear(entities=[obstacle], clearance=0.5, entity=env.robot), env
    )

    # Half way in from the clearance distance
    assert torch.allclose(fn(env), torch.tensor([0.5]), atol=1e-6)

    obstacle._pos = torch.tensor([[0.1, 0.0, 0.0]])
    assert torch.allclose(fn(env), torch.tensor([0.8]), atol=1e-6)


def test_keep_clear_only_counts_the_nearest_obstacle(env):
    """Threading a gap is no worse than passing one obstacle at the same distance."""
    env.num_envs = 1
    env.robot = FakeBody(torch.tensor([[0.0, 0.0, 0.0]]))
    near = FakeBody(torch.tensor([[0.25, 0.0, 0.0]]))

    alone = built(
        rewards.keep_clear(entities=[near], clearance=0.5, entity=env.robot), env
    )

    crowded = built(
        rewards.keep_clear(
            entities=[near, FakeBody(torch.tensor([[-0.3, 0.0, 0.0]]))],
            clearance=0.5,
            entity=env.robot,
        ),
        env,
    )

    assert torch.allclose(alone(env), crowded(env))


def test_keep_clear_ignores_height(env):
    """An obstacle is in the way or not; how tall it is doesn't change the clearance."""
    env.num_envs = 1
    env.robot = FakeBody(torch.tensor([[0.0, 0.0, 0.0]]))
    fn = built(
        rewards.keep_clear(
            entities=[FakeBody(torch.tensor([[0.25, 0.0, 9.0]]))],
            clearance=0.5,
            entity=env.robot,
        ),
        env,
    )

    assert torch.allclose(fn(env), torch.tensor([0.5]), atol=1e-6)


"""
action_rate_l2 scoped to one action manager
"""


class FakeScopedActionManager:
    def __init__(self, num_actions):
        self.num_actions = num_actions


def test_action_rate_l2_counts_every_action_by_default(env):
    env.num_envs = 1
    env.actions = torch.tensor([[0.5, 0.5, 0.5]])
    env.last_actions = torch.tensor([[0.0, 0.0, 0.0]])
    fn = built(rewards.action_rate_l2(), env)

    assert torch.allclose(fn(env), torch.tensor([0.75]))  # three changes of 0.5


def test_action_rate_l2_can_be_scoped_to_one_action_manager(env):
    """The wheels are penalized for jerking about; the swept sensor is left alone."""
    env.num_envs = 1
    wheels = FakeScopedActionManager(num_actions=2)
    head = FakeScopedActionManager(num_actions=1)
    env.managers = {"action": [wheels, head]}

    env.actions = torch.tensor([[0.5, 0.5, 9.0]])
    env.last_actions = torch.tensor([[0.0, 0.0, 0.0]])

    fn = built(rewards.action_rate_l2(action_manager=wheels), env)

    # Only the first two columns count, so the head's wild swing is ignored
    assert torch.allclose(fn(env), torch.tensor([0.5]))


def test_action_rate_l2_scopes_to_a_manager_that_is_not_first(env):
    env.num_envs = 1
    wheels = FakeScopedActionManager(num_actions=2)
    head = FakeScopedActionManager(num_actions=1)
    env.managers = {"action": [wheels, head]}

    env.actions = torch.tensor([[9.0, 9.0, 0.5]])
    env.last_actions = torch.tensor([[0.0, 0.0, 0.0]])

    fn = built(rewards.action_rate_l2(action_manager=head), env)

    assert torch.allclose(fn(env), torch.tensor([0.25]))


def test_action_rate_l2_rejects_an_unregistered_action_manager(env):
    env.managers = {"action": [FakeScopedActionManager(num_actions=2)]}
    fn = rewards.action_rate_l2(action_manager=FakeScopedActionManager(num_actions=1))
    fn.context(env)

    with pytest.raises(ValueError, match="not registered with this environment"):
        fn.safe_build()


"""
Power and actuator effort
"""


class FakePowerMonitor:
    def __init__(self, dof_power, dof_groups=None):
        self.dof_power = dof_power
        self.dof_groups = dof_groups


class FakeActuatorMonitor:
    def __init__(self, saturated=None):
        self.dof_saturated = saturated


def test_electrical_power_sums_the_motor_power(env):
    monitor = FakePowerMonitor(torch.tensor([[1.0, 2.0, 3.0]]))
    fn = built(rewards.electrical_power(power_monitor=monitor), env)

    assert torch.allclose(fn(env), torch.tensor([6.0]))


def test_electrical_power_can_count_one_dof_group(env):
    monitor = FakePowerMonitor(
        torch.tensor([[1.0, 2.0, 3.0]]), dof_groups={"hip": [0, 2], "knee": [1]}
    )
    fn = built(rewards.electrical_power(power_monitor=monitor, dof_group="hip"), env)

    assert torch.allclose(fn(env), torch.tensor([4.0]))


def test_electrical_power_rejects_an_unknown_dof_group(env):
    monitor = FakePowerMonitor(torch.zeros(1, 3), dof_groups={"hip": [0]})
    with pytest.raises(AssertionError, match="no DOF group 'tail'"):
        built(rewards.electrical_power(power_monitor=monitor, dof_group="tail"), env)


def test_torque_saturation_is_the_fraction_of_saturated_joints(env):
    monitor = FakeActuatorMonitor(
        saturated=torch.tensor([[True, False, False, False], [True, True, True, True]])
    )
    fn = built(rewards.torque_saturation(actuator_monitor=monitor), env)

    assert torch.allclose(fn(env), torch.tensor([0.25, 1.0]))
