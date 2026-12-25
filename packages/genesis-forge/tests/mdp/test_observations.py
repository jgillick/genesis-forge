"""Numerical behavior of the observation functions in genesis_forge.mdp.observations."""

import math
from types import SimpleNamespace

import pytest
import torch
from helpers import built

from genesis_forge.mdp import observations

UPRIGHT = torch.tensor([[1.0, 0.0, 0.0, 0.0]])


def yaw_quat(yaw):
    """A quaternion turned ``yaw`` radians around z, for one environment."""
    return torch.tensor([[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]])


class FakeEntity:
    """An entity with the given world-frame state. Upright and still by default."""

    def __init__(self, pos=None, quat=None, vel=None, ang=None):
        self._pos = pos if pos is not None else torch.zeros((1, 3))
        self._quat = quat if quat is not None else UPRIGHT
        self._vel = vel if vel is not None else torch.zeros((1, 3))
        self._ang = ang if ang is not None else torch.zeros((1, 3))

    def get_pos(self):
        return self._pos

    def get_quat(self):
        return self._quat

    def get_vel(self):
        return self._vel

    def get_ang(self):
        return self._ang


class FakeActuatorManager:
    def __init__(self, pos=None, vel=None, force=None):
        self._pos, self._vel, self._force = pos, vel, force

    def get_dofs_position(self):
        return self._pos

    def get_dofs_velocity(self):
        return self._vel

    def get_dofs_force(self, clip_to_max_force=False):
        return self._force * (0.5 if clip_to_max_force else 1.0)


"""
entity_projected_gravity
"""


def test_entity_projected_gravity_reads_the_entitys_orientation(env):
    fn = built(observations.entity_projected_gravity(entity=FakeEntity()), env)

    assert torch.allclose(fn(env), torch.tensor([[0.0, 0.0, -1.0]]), atol=1e-6)


def test_entity_projected_gravity_falls_back_to_the_env_robot(env):
    env.robot = FakeEntity(quat=torch.tensor([[0.0, 1.0, 0.0, 0.0]]))  # upside down

    fn = built(observations.entity_projected_gravity(entity=env.robot), env)

    assert torch.allclose(fn(env), torch.tensor([[0.0, 0.0, 1.0]]), atol=1e-6)


"""
entity_linear_velocity / entity_angular_velocity
"""


def test_entity_linear_velocity_is_in_the_entitys_own_frame(env):
    """Yawed 90 degrees left, so travelling along world +x is motion along its own -y."""
    entity = FakeEntity(quat=yaw_quat(math.pi / 2), vel=torch.tensor([[1.0, 0.0, 0.0]]))

    fn = built(observations.entity_linear_velocity(entity=entity), env)

    assert torch.allclose(fn(env), torch.tensor([[0.0, -1.0, 0.0]]), atol=1e-6)


def test_entity_angular_velocity_is_in_the_entitys_own_frame(env):
    entity = FakeEntity(quat=yaw_quat(math.pi / 2), ang=torch.tensor([[1.0, 0.0, 0.0]]))

    fn = built(observations.entity_angular_velocity(entity=entity), env)

    assert torch.allclose(fn(env), torch.tensor([[0.0, -1.0, 0.0]]), atol=1e-6)


"""
The deprecated entity_manager param
"""


def test_a_deprecated_entity_manager_still_names_the_entity(env):
    """It is only read for the entity it holds, so a bare namespace is enough."""
    entity = FakeEntity(vel=torch.tensor([[0.4, 0.0, 0.0]]))

    fn = built(
        observations.entity_linear_velocity(
            entity_manager=SimpleNamespace(entity=entity)
        ),
        env,
    )

    assert torch.allclose(fn(env), torch.tensor([[0.4, 0.0, 0.0]]), atol=1e-6)


def test_entity_wins_over_the_deprecated_entity_manager(env):
    direct = FakeEntity()
    fn = observations.entity_linear_velocity(
        entity=direct, entity_manager=SimpleNamespace(entity=FakeEntity())
    )

    assert built(fn, env)._entity is direct


"""
command
"""


def test_command_is_the_command_managers_observation(env):
    class FakeCommandManager:
        def observation(self, env):
            return torch.tensor([[0.5, 0.0, 0.1]])

    fn = built(observations.command(command_manager=FakeCommandManager()), env)
    assert torch.equal(fn(env), torch.tensor([[0.5, 0.0, 0.1]]))


"""
entity_dofs_position / velocity / force -- actuator_manager (or action_manager, for
velocity) takes priority over the raw entity path
"""


def test_dofs_position_prefers_actuator_manager_over_entity(env):
    actuator = FakeActuatorManager(pos=torch.tensor([[1.0, 2.0]]))

    class FakeEntityWithDofs:
        def get_dofs_position(self, dofs_idx):
            return torch.tensor([[9.0, 9.0]])

    env.robot = FakeEntityWithDofs()
    fn = built(
        observations.entity_dofs_position(actuator_manager=actuator, entity=env.robot),
        env,
    )
    assert torch.equal(fn(env), torch.tensor([[1.0, 2.0]]))


class FakeActionManager:
    """Controls a subset of the actuator's DOFs."""

    def get_dofs_position(self):
        return torch.tensor([[5.0]])

    def get_dofs_velocity(self):
        return torch.tensor([[6.0]])


def test_dofs_position_prefers_action_manager_over_actuator_manager(env):
    actuator = FakeActuatorManager(pos=torch.tensor([[1.0, 2.0]]))
    fn = built(
        observations.entity_dofs_position(
            action_manager=FakeActionManager(), actuator_manager=actuator
        ),
        env,
    )
    assert torch.equal(fn(env), torch.tensor([[5.0]]))


def test_dofs_velocity_prefers_action_manager_over_actuator_manager(env):
    actuator = FakeActuatorManager(vel=torch.tensor([[1.0, 2.0]]))
    fn = built(
        observations.entity_dofs_velocity(
            action_manager=FakeActionManager(), actuator_manager=actuator
        ),
        env,
    )
    assert torch.equal(fn(env), torch.tensor([[6.0]]))


def test_dofs_force_clip_to_max_force_is_passed_through(env):
    actuator = FakeActuatorManager(force=torch.tensor([[10.0, 10.0]]))
    fn = built(
        observations.entity_dofs_force(
            actuator_manager=actuator, clip_to_max_force=True, entity=FakeEntity()
        ),
        env,
    )
    assert torch.equal(fn(env), torch.tensor([[5.0, 5.0]]))


def test_dofs_force_without_actuator_manager_zeros_reset_envs(env):
    class FakeEntityWithDofs:
        def get_dofs_force(self, dofs_idx):
            return torch.ones(env.num_envs, 2)

    env.robot = FakeEntityWithDofs()
    env.reset_envs_mask[1] = True
    fn = built(observations.entity_dofs_force(entity=env.robot), env)
    expected = torch.ones(env.num_envs, 2)
    expected[1] = 0.0
    assert torch.equal(fn(env), expected)


def test_dofs_velocity_prefers_actuator_manager_over_entity(env):
    actuator = FakeActuatorManager(vel=torch.tensor([[1.0, 2.0]]))

    class FakeEntityWithDofs:
        def get_dofs_velocity(self, dofs_idx):
            return torch.tensor([[9.0, 9.0]])

    env.robot = FakeEntityWithDofs()
    fn = built(
        observations.entity_dofs_velocity(actuator_manager=actuator, entity=env.robot),
        env,
    )
    assert torch.equal(fn(env), torch.tensor([[1.0, 2.0]]))


def test_dofs_velocity_falls_back_to_entity(env):
    class FakeEntityWithDofs:
        def get_dofs_velocity(self, dofs_idx):
            assert dofs_idx == [0, 1]
            return torch.tensor([[3.0, 4.0]])

    env.robot = FakeEntityWithDofs()
    fn = built(
        observations.entity_dofs_velocity(dofs_idx=[0, 1], entity=env.robot), env
    )
    assert torch.equal(fn(env), torch.tensor([[3.0, 4.0]]))


def test_dofs_velocity_prefers_explicit_entity_over_env_robot(env):
    class FakeEntityWithDofs:
        def __init__(self, value):
            self._value = value

        def get_dofs_velocity(self, dofs_idx):
            return self._value

    env.robot = FakeEntityWithDofs(torch.tensor([[9.0, 9.0]]))
    other_entity = FakeEntityWithDofs(torch.tensor([[3.0, 4.0]]))
    fn = built(observations.entity_dofs_velocity(entity=other_entity), env)
    assert torch.equal(fn(env), torch.tensor([[3.0, 4.0]]))


"""
read_imu
"""


def test_read_imu_concatenates_lin_acc_and_ang_vel(env):
    class Reading:
        lin_acc = torch.tensor([[1.0, 2.0, 3.0]])
        ang_vel = torch.tensor([[4.0, 5.0, 6.0]])

    class FakeImu:
        def read(self):
            return Reading()

    fn = built(observations.read_imu(imu=FakeImu()), env)
    assert torch.equal(fn(env), torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]))


"""
raycaster_distance
"""


class FakeRaycasterSensor:
    def __init__(self, distances, max_range=None):
        self._distances = distances
        if max_range is not None:
            self._options = type("Options", (), {"max_range": max_range})()

    def read(self):
        return type("Reading", (), {"distances": self._distances})()


def test_raycaster_distance_min_reduces_to_nearest_reading(env):
    distances = torch.tensor([[[2.0, 3.0], [0.5, 4.0]], [[1.0, 1.5], [2.5, 3.5]]])
    fn = built(
        observations.raycaster_distance(
            sensor=FakeRaycasterSensor(distances), reduce="min"
        ),
        env,
    )
    assert torch.equal(fn(env), torch.tensor([[0.5], [1.0]]))


def test_raycaster_distance_defaults_to_keeping_every_ray(env):
    """The lossy reduction is opt-in: a default that quietly discards which direction a
    reading came from is very hard to notice from the outside."""
    distances = torch.tensor([[[2.0, 3.0], [0.5, 4.0]]])
    fn = built(
        observations.raycaster_distance(sensor=FakeRaycasterSensor(distances)), env
    )
    assert torch.equal(fn(env), torch.tensor([[2.0, 3.0, 0.5, 4.0]]))


def test_raycaster_distance_normalizes_by_sensor_max_range(env):
    distances = torch.tensor([[[2.0, 4.0]]])
    fn = built(
        observations.raycaster_distance(
            sensor=FakeRaycasterSensor(distances, max_range=4.0),
            reduce="min",
            normalize=True,
        ),
        env,
    )
    assert torch.equal(fn(env), torch.tensor([[0.5]]))


def test_raycaster_distance_explicit_max_range_overrides_sensor(env):
    distances = torch.tensor([[[1.0]]])
    fn = built(
        observations.raycaster_distance(
            sensor=FakeRaycasterSensor(distances, max_range=4.0),
            normalize=True,
            max_range=2.0,
        ),
        env,
    )
    assert torch.equal(fn(env), torch.tensor([[0.5]]))


def test_raycaster_distance_normalize_without_max_range_raises(env):
    fn = observations.raycaster_distance(
        sensor=FakeRaycasterSensor(torch.zeros((1, 1))), normalize=True
    )
    fn.context(env)
    with pytest.raises(ValueError, match="max range"):
        fn.safe_build()


"""
current_actions
"""


def test_current_actions_falls_back_to_env_actions(env):
    env.actions = torch.tensor([[0.1, 0.2]])
    fn = built(observations.current_actions(), env)
    assert torch.equal(fn(env), torch.tensor([[0.1, 0.2]]))


def test_current_actions_falls_back_to_zeros_before_first_step(env):
    env.num_envs = 4
    env.num_actions = 3
    env.actions = None
    fn = built(observations.current_actions(), env)
    assert torch.equal(fn(env), torch.zeros((4, 3)))


def test_current_actions_prefers_action_manager(env):
    class FakeActionManager:
        raw_actions = torch.tensor([[9.0]])

    env.actions = torch.tensor([[0.1]])
    fn = built(observations.current_actions(action_manager=FakeActionManager()), env)
    assert torch.equal(fn(env), torch.tensor([[9.0]]))


"""
Contacts
"""


class FakeContactManager:
    def __init__(self, contacts):
        self.contacts = contacts


def test_contact_force_is_the_norm_of_contacts(env):
    contacts = torch.tensor([[[3.0, 4.0, 0.0]]])  # norm = 5
    fn = built(
        observations.contact_force(contact_manager=FakeContactManager(contacts)), env
    )
    assert torch.allclose(fn(env), torch.tensor([[5.0]]))


def test_has_contact_thresholds_per_link(env):
    contacts = torch.tensor([[[3.0, 4.0, 0.0], [0.1, 0.0, 0.0]]])  # norms: 5.0, 0.1
    fn = built(
        observations.has_contact(
            contact_manager=FakeContactManager(contacts), threshold=1.0
        ),
        env,
    )
    assert torch.equal(fn(env), torch.tensor([[1.0, 0.0]]))


"""
height_scan
"""


class FakeTerrainManager:
    """Ground height is ``slope * x``, so a point's height shows where it was sampled."""

    def __init__(self, slope=0.0, height=0.0):
        """Ground at ``height + slope * x``."""
        self.slope = slope
        self.height = height

    def get_terrain_height(self, x, y):
        """The ground height at each point."""
        return self.height + self.slope * x


def scan(env, terrain, pos=(0.0, 0.0, 0.0), quat=None, **params):
    """Build a height_scan for one base at ``pos``, and return it with one scan's values."""
    entity = FakeEntity(
        pos=torch.tensor([pos]), quat=quat if quat is not None else yaw_quat(0.0)
    )
    fn = built(
        observations.height_scan(terrain_manager=terrain, entity=entity, **params),
        env,
    )
    return fn, fn(env)


"""
base_height
"""


class FakeEntityWithPos:
    """An entity whose base is at the given positions."""

    def __init__(self, pos):
        self.pos = pos

    def get_pos(self):
        return self.pos


def test_base_height_is_the_base_z(env):
    entity = FakeEntityWithPos(torch.tensor([[1.0, 2.0, 0.4], [0.0, 0.0, 0.3]]))
    fn = built(observations.base_height(entity=entity), env)
    assert torch.allclose(fn(env), torch.tensor([[0.4], [0.3]]))


def test_base_height_is_measured_from_the_terrain(env):
    """Ground at 0.5 * x: a base at x=1.0, z=0.9 is 0.4 above it."""
    entity = FakeEntityWithPos(torch.tensor([[1.0, 0.0, 0.9]]))
    fn = built(
        observations.base_height(
            entity=entity, terrain_manager=FakeTerrainManager(slope=0.5)
        ),
        env,
    )
    assert torch.allclose(fn(env), torch.tensor([[0.4]]))


def test_base_height_falls_back_to_env_robot(env):
    env.robot = FakeEntityWithPos(torch.tensor([[0.0, 0.0, 0.25]]))
    fn = built(observations.base_height(), env)
    assert torch.allclose(fn(env), torch.tensor([[0.25]]))


def test_height_scan_default_grid_has_187_points(env):
    """The default 1.6m x 1.0m grid at 0.1m gives 17 x 11 points."""
    _, values = scan(env, FakeTerrainManager())

    assert values.shape == (1, 187)


def test_height_scan_is_base_height_minus_ground_minus_offset(env):
    """A base at 0.5m over ground at 0.1m, with a 0.3m offset, reads 0.1 everywhere."""
    _, values = scan(
        env, FakeTerrainManager(height=0.1), pos=(0.0, 0.0, 0.5), offset=0.3
    )

    assert torch.allclose(values, torch.full((1, 187), 0.1))


def test_height_scan_grid_spans_the_size_around_the_base(env):
    """A 2m x 1m grid at 0.5m samples 5 x 3 points, from 1m behind the base to 1m ahead."""
    # Ground height equals x, so the values reveal where each point was sampled
    _, values = scan(
        env,
        FakeTerrainManager(slope=1.0),
        pos=(10.0, 0.0, 0.0),
        size=(2.0, 1.0),
        resolution=0.5,
    )

    sampled_x = -values[0]
    assert values.shape == (1, 15)  # 5 x 3
    assert torch.isclose(sampled_x.min(), torch.tensor(9.0))
    assert torch.isclose(sampled_x.max(), torch.tensor(11.0))


def test_height_scan_grid_stays_centered_when_the_size_is_not_a_multiple(env):
    """A 1m side at 0.3m fits 4 points, trimmed evenly so the grid stays centered."""
    _, values = scan(
        env,
        FakeTerrainManager(slope=1.0),
        pos=(10.0, 0.0, 0.0),
        size=(1.0, 1.0),
        resolution=0.3,
    )

    sampled_x = -values[0]
    assert values.shape == (1, 16)  # 4 x 4
    assert torch.isclose(sampled_x.min(), torch.tensor(9.55))
    assert torch.isclose(sampled_x.max(), torch.tensor(10.45))


def test_height_scan_steps_along_x_first(env):
    """The first points step along x, then the next row starts back at the lowest x."""
    _, values = scan(
        env, FakeTerrainManager(slope=1.0), size=(1.0, 1.0), resolution=0.5
    )

    assert torch.allclose(-values[0, :4], torch.tensor([-0.5, 0.0, 0.5, -0.5]))


def test_height_scan_offset_defaults_to_zero(env):
    """Without an offset, the values are the base's height above the ground."""
    fn = observations.height_scan(
        terrain_manager=FakeTerrainManager(), entity=FakeEntity()
    )

    assert fn.offset == 0.0


def test_height_scan_turns_with_the_heading(env):
    """Turned 90 degrees, a grid that is long in x samples along world y instead."""
    # Turned 90 degrees, the grid's length runs along world y, so x barely varies
    _, values = scan(
        env,
        FakeTerrainManager(slope=1.0),
        quat=yaw_quat(math.pi / 2),
        size=(2.0, 0.0001),
        resolution=0.5,
    )

    assert torch.allclose(values, torch.zeros_like(values), atol=1e-4)


def test_height_scan_ignores_pitch(env):
    """A pitched base still scans level ground ahead of it."""
    pitch = math.radians(20)
    quat = torch.tensor([[math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0]])
    _, level = scan(env, FakeTerrainManager(slope=1.0))
    _, pitched = scan(env, FakeTerrainManager(slope=1.0), quat=quat)

    assert torch.allclose(level, pitched, atol=1e-5)


def test_height_scan_scans_each_env_around_its_own_base(env):
    """Each environment's grid is centered on its own base."""
    entity = FakeEntity(
        pos=torch.tensor([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]),
        quat=torch.cat([yaw_quat(0.0), yaw_quat(0.0)]),
    )
    fn = built(
        observations.height_scan(
            terrain_manager=FakeTerrainManager(slope=1.0), entity=entity
        ),
        env,
    )

    values = fn(env)

    assert torch.isclose(-values[1].mean() - -values[0].mean(), torch.tensor(5.0))


@pytest.mark.parametrize(
    "params",
    [
        {"resolution": 0.0},
        {"size": (1.0, -1.0)},
    ],
)
def test_height_scan_rejects_bad_params(env, params):
    """A zero resolution or a negative size fails at build."""
    with pytest.raises(ValueError):
        scan(env, FakeTerrainManager(), **params)


def test_height_scan_rebuilds_the_grid_when_the_size_changes(env):
    """Assigning a new size rebuilds the grid, so a curriculum can change it."""
    fn, _ = scan(env, FakeTerrainManager())

    fn.size = (1.0, 1.0)

    assert fn(env).shape == (1, 121)


"""
Power
"""


class FakePowerMonitor:
    def __init__(self, dof_power):
        self.dof_power = dof_power


def test_dof_power_returns_the_power_per_motor(env):
    power = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    fn = built(observations.dof_power(power_monitor=FakePowerMonitor(power)), env)

    assert torch.equal(fn(env), power)


"""
padding
"""


def test_padding_returns_zeros_of_its_size(env):
    fn = built(observations.padding(size=4), env)
    assert torch.equal(fn(env), torch.zeros((env.num_envs, 4)))


@pytest.mark.parametrize("size", [0, -1, 1.5, True])
def test_padding_refuses_a_malformed_size(env, size):
    with pytest.raises(ValueError, match="padding size"):
        built(observations.padding(size=size), env)
