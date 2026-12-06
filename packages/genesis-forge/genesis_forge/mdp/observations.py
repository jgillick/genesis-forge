from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import torch
import torch.nn.functional as F
from genesis import gs

from genesis_forge.genesis_env import GenesisEnv
from genesis_forge.managers import (
    ActuatorManager,
    CommandManager,
    ContactManager,
    EntityManager,
    MdpFn,
    PowerMonitor,
    TerrainManager,
)
from genesis_forge.managers.action.base import BaseActionManager
from genesis_forge.utils import (
    entity_ang_vel,
    entity_lin_vel,
    heading_from_quat,
)
from genesis_forge.utils import (
    entity_projected_gravity as get_entity_projected_gravity,
)

if TYPE_CHECKING:
    from genesis.engine.entities import RigidEntity
    from genesis.engine.sensors.imu import IMUSensor

"""
Entity Observations
"""


@dataclass(kw_only=True, eq=False)
class entity_linear_velocity(MdpFn):
    """
    The linear velocity of the entity's base link, in the entity's local frame.

    Args:
        entity_manager: The entity manager for the robot/entity the observation is being computed for.
                        This is slightly more performant than using the `entity` parameter.
        entity: The entity to compute the observation for. Defaults to `env.robot`. This isn't necessary if `entity_manager` is provided.

    Tags: motion
    """

    entity_manager: EntityManager | None = None
    entity: RigidEntity | None = None

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        if self.entity_manager is not None:
            return self.entity_manager.get_linear_velocity()
        entity = self.entity if self.entity is not None else env.robot
        return entity_lin_vel(entity)


@dataclass(kw_only=True, eq=False)
class entity_angular_velocity(MdpFn):
    """
    The angular velocity of the entity's base link, in the entity's local frame.

    Args:
        entity_manager: The entity manager for the robot/entity the observation is being computed for.
                        This is slightly more performant than using the `entity` parameter.
        entity: The entity to compute the observation for. Defaults to `env.robot`. This isn't necessary if `entity_manager` is provided.

    Tags: motion
    """

    entity_manager: EntityManager | None = None
    entity: RigidEntity | None = None

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        if self.entity_manager is not None:
            return self.entity_manager.get_angular_velocity()
        entity = self.entity if self.entity is not None else env.robot
        return entity_ang_vel(entity)


@dataclass(kw_only=True, eq=False)
class entity_projected_gravity(MdpFn):
    """
    The projected gravity of the entity's base link, in the entity's local frame.

    Args:
        entity_manager: The entity manager for the robot/entity the observation is being computed for.
                        This is slightly more performant than using the `entity` parameter.
        entity: The entity to compute the observation for. Defaults to `env.robot`. This isn't necessary if `entity_manager` is provided.

    Tags: posture
    """

    entity_manager: EntityManager | None = None
    entity: RigidEntity | None = None

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        if self.entity_manager is not None:
            return self.entity_manager.get_projected_gravity()
        entity = self.entity if self.entity is not None else env.robot
        return get_entity_projected_gravity(entity)


@dataclass(kw_only=True, eq=False)
class base_height(MdpFn):
    """
    The height of the entity's base link, as a single value. Your real robot probably can't
    measure this, so it's most useful as a privileged observation for the critic.

    Args:
        entity_manager: The entity manager for the robot/entity.
        entity: The entity to measure. Defaults to `env.robot`. This isn't necessary if `entity_manager` is provided.
        terrain_manager: Measure the height above the terrain under the base, rather than above the world's origin.

    Tags: posture, terrain
    """

    entity_manager: EntityManager | None = None
    entity: RigidEntity | None = None
    terrain_manager: TerrainManager | None = None

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        if self.entity_manager is not None:
            base_pos = self.entity_manager.base_pos
        else:
            entity = self.entity if self.entity is not None else env.robot
            base_pos = cast(torch.Tensor, entity.get_pos())
        height = base_pos[:, 2:3]
        if self.terrain_manager is not None:
            ground = self.terrain_manager.get_terrain_height(
                base_pos[:, 0], base_pos[:, 1]
            )
            height = height - ground.unsqueeze(-1)
        return height


"""
Sensor observations
"""


@dataclass(kw_only=True, eq=False)
class read_imu(MdpFn):
    """
    Makes an IMU reading and returns the concatenated linear acceleration and angular velocity readings.
    Shape ``(num_envs, 6)``: ``[lin_acc_xyz, ang_vel_xyz]`` for each environment.

    Args:
        imu: The IMU sensor to read from.

    Example::

        self.imu = gs.sensors.IMU(
            entity_idx=self.robot.idx,
            pos_offset=(0.24, 0.0, 0.0),
            euler_offset=(0.0, 0.0, 0.0),
        )

        ...

        ObservationManager(
            self,
            cfg={
                "imu_sensor": {
                    "fn": observations.read_imu(imu=self.imu),
                },
            }
        )

    Tags: sensors, motion
    """

    imu: gs.sensors.IMUSensor

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        value = self.imu.read()
        return torch.cat([value.lin_acc, value.ang_vel], dim=-1)


@dataclass(kw_only=True, eq=False)
class imu_projected_gravity(MdpFn):
    """
    Estimates the projected gravity vector from an IMU sensor's accelerometer and
    gyroscope readings, using a complementary filter.
    Shape ``(num_envs, 3)``, in the IMU's local frame.

    Each step, the previous estimate is propagated by the gyro reading (a first-order
    approximation of rotating the body-frame gravity vector opposite to the measured
    body rotation) and then pulled towards the accelerometer reading, negated and
    normalized -- under quasi-static conditions (no significant linear acceleration)
    an accelerometer measures specific force pointing opposite to gravity. The two are
    blended by ``correction_gain`` and re-normalized.

    Because the estimate is derived entirely from the IMU's `lin_acc`/`ang_vel`
    readings, any noise, bias, delay or drift configured on the sensor carries through
    into the resulting value -- unlike `entity_projected_gravity`, which reads the
    entity's true orientation directly.

    Args:
        imu_sensor: The IMU sensor to read from.
        correction_gain: How strongly the accelerometer corrects the gyro-propagated
            estimate each step, in (0, 1]. Higher values track the accelerometer more
            closely (less drift, but more sensitive to non-gravity acceleration);
            lower values rely more on the gyro propagation (smoother, but drifts
            without correction).

    Example::

        self.imu = self.scene.add_sensor(
            gs.sensors.IMU(
                entity_idx=self.robot.idx,
                pos_offset=(0.24, 0.0, 0.0),
                euler_offset=(0.0, 0.0, 0.0),
                acc_noise=(0.01, 0.01, 0.01),
                gyro_noise=(0.01, 0.01, 0.01),
                acc_random_walk=(0.001, 0.001, 0.001),
                gyro_random_walk=(0.001, 0.001, 0.001),
                delay=self.dt,
                jitter=self.dt,
            )
        )

        ...

        ObservationManager(
            self,
            cfg={
                "projected_gravity": {
                    "fn": observations.imu_projected_gravity(
                        imu_sensor=self.imu,
                    ),
                },
            }
        )

    Tags: sensors, posture
    """

    imu_sensor: IMUSensor
    correction_gain: float = 0.02

    def build(self):
        self._estimate = torch.zeros(
            (self.env.num_envs, 3), device=gs.device, dtype=gs.tc_float
        )
        self._estimate[:, 2] = -1.0

    def reset(self, envs_idx):
        self._estimate[envs_idx] = 0.0
        self._estimate[envs_idx, 2] = -1.0

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        reading = self.imu_sensor.read()

        gyro_estimate = self._estimate - env.dt * torch.cross(
            reading.ang_vel, self._estimate, dim=-1
        )
        accel_estimate = -F.normalize(reading.lin_acc, dim=-1)

        blended = (
            1.0 - self.correction_gain
        ) * gyro_estimate + self.correction_gain * accel_estimate
        self._estimate = F.normalize(blended, dim=-1)

        return self._estimate


@dataclass(kw_only=True, eq=False)
class raycaster_distance(MdpFn):
    """
    Distance reading(s) from a raycaster-based sensor (`gs.sensors.Raycaster`, `gs.sensors.Lidar`,
    or `gs.sensors.DepthCamera`).
    Shape ``(num_envs, num_rays)`` for "flatten", or ``(num_envs, 1)`` for "min".

    With ``reduce="flatten"`` (the default), returns every ray distance as a flat vector,
    keeping which direction each reading came from — what a lidar, depth camera, or any
    multi-ray pattern is for.

    With ``reduce="min"``, returns only the smallest distance across all of the sensor's
    rays, which models a sensor that reports a single nearest echo, like an ultrasonic
    range finder.

    !!! warning "``min`` throws away direction"
        A single nearest distance says *something is this far away* without saying where
        it is. A policy given only that cannot tell an obstacle dead ahead from one just
        off to the side, so it cannot know which way to steer around it. Use ``min`` when
        the real sensor genuinely reports one number, and expect to give the policy some
        other way to work out direction -- an aimable sensor, more sensors, or a history
        of readings to infer it from.

    Args:
        sensor: The raycaster sensor to read from, as returned by `scene.add_sensor()`.
        reduce: How to reduce the ray distances: "flatten" (default) for every reading as a
                flat vector, "min" for the nearest reading alone.
        normalize: Divide the distances by the sensor's max range, scaling them to [0, 1].
        max_range: The range to normalize by. If not set, it is read from the sensor's options.

    Example::

        # In the environment's __init__ (sensors must be added before the scene is built):
        self.ultrasonic = self.scene.add_sensor(
            gs.sensors.Raycaster(
                pattern=gs.sensors.SphericalPattern(fov=(15.0, 15.0), n_points=(5, 5)),
                entity_idx=self.robot.idx,
                link_idx_local=self.robot.get_link("head").idx_local,
                max_range=4.0,
                return_points=False,
            )
        )

        # In config():
        ObservationManager(
            self,
            cfg={
                "ultrasonic": {
                    "fn": observations.raycaster_distance(
                        sensor=self.ultrasonic, reduce="min", normalize=True
                    ),
                },
            },
        )

    Tags: sensors
    """

    sensor: gs.sensors.RaycasterSensor
    reduce: Literal["min", "flatten"] = "flatten"
    normalize: bool = False
    max_range: float | None = None

    def build(self):
        self._max_range = self.max_range
        if self._max_range is None:
            options = getattr(self.sensor, "_options", None)
            self._max_range = getattr(options, "max_range", None)
        if self.normalize and self._max_range is None:
            raise ValueError(
                "Could not determine the sensor's max range for normalization. "
                "Set the max_range parameter explicitly."
            )

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        distances = self.sensor.read().distances.flatten(start_dim=1)
        if self.reduce == "min":
            distances = distances.amin(dim=1, keepdim=True)
        if self.normalize:
            assert self._max_range is not None
            distances = distances / self._max_range
        return distances


"""
Terrain observations
"""


@dataclass(kw_only=True, eq=False)
class height_scan(MdpFn):
    """
    Terrain heights in a grid around the entity's base, relative to the base.

    Shape ``(num_envs, n_points)``, where ``n_points`` is
    ``(floor(length / resolution) + 1) * (floor(width / resolution) + 1)`` -- 187 for the
    default grid. The grid is always centered on the base.

    Each value is ``base_z - ground_z - offset``. Ground at ``offset`` below the base
    reads as 0, higher ground is negative, and lower ground is positive.

    The grid turns with the base's heading, but stays level when the base tilts. The values
    step along x first: the first row of points runs from the back of the grid to the front,
    at the grid's rightmost y, then the next row, and so on.

    This is often given to the critic only (an ``ObservationManager`` named ``"critic"``),
    since a real robot needs its own height map to give it to the policy.

    Args:
        terrain_manager: The terrain manager to measure ground heights with.
        offset: Subtracted from every value. This could be set to the robot's standing height,
                so flat ground reads close to 0.
        size: The ``(length, width)`` of the grid, in meters, along the entity's x and y axes.
        resolution: The spacing between grid points, in meters.
        entity_manager: The entity manager for the entity.
        entity: The entity to scan around. Defaults to ``env.robot``.
                Not necessary if ``entity_manager`` is provided.

    Example::

        ObservationManager(
            self,
            name="critic",
            cfg={
                "height_scan": {
                    "fn": observations.height_scan(
                        terrain_manager=self.terrain_manager,
                        entity_manager=self.robot_manager,
                        offset=0.3,  # the robot's standing height
                    ),
                    "noise": 0.1,
                    "clip": (-1.0, 1.0),
                },
            },
        )

    Tags: sensors, terrain
    """

    terrain_manager: TerrainManager
    offset: float = 0.0
    size: tuple[float, float] = (1.6, 1.0)
    resolution: float = 0.1
    entity_manager: EntityManager | None = None
    entity: RigidEntity | None = None

    def build(self):
        """
        Check the params, and build the grid of scan points around the base, in the
        base's frame.
        """
        if self.resolution <= 0:
            raise ValueError(
                f"height_scan resolution must be positive, got {self.resolution}."
            )
        if len(self.size) != 2 or any(length <= 0 for length in self.size):
            raise ValueError(
                f"height_scan size must be two positive lengths, got {self.size!r}."
            )

        # The points along each axis, centered on the base. A length that isn't a multiple of
        # the resolution is cut short evenly at both ends.
        length, width = self.size
        x = self._centered_points(length)
        y = self._centered_points(width)

        # Every (x, y) pair, in the base's frame, with x changing fastest
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        self._grid_x = grid_x.flatten()
        self._grid_y = grid_y.flatten()

    def _centered_points(self, length: float) -> torch.Tensor:
        """Points ``resolution`` apart, spanning up to ``length``, centered on 0."""
        n_points = math.floor(length / self.resolution + 1e-6) + 1
        steps = torch.arange(n_points, device=gs.device, dtype=gs.tc_float)
        return (steps - (n_points - 1) / 2) * self.resolution

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        """
        Measure the terrain under every scan point, relative to the base, for every
        environment.
        """
        if self.entity_manager is not None:
            base_pos = self.entity_manager.base_pos
            base_quat = self.entity_manager.base_quat
        else:
            entity = self.entity if self.entity is not None else env.robot
            base_pos = cast(torch.Tensor, entity.get_pos())
            base_quat = cast(torch.Tensor, entity.get_quat())

        # Turn the grid to each entity's heading, and place it around the base
        heading = heading_from_quat(base_quat)
        cos = torch.cos(heading)[:, None]
        sin = torch.sin(heading)[:, None]
        x = base_pos[:, 0:1] + cos * self._grid_x - sin * self._grid_y
        y = base_pos[:, 1:2] + sin * self._grid_x + cos * self._grid_y

        # One height query for every point in every environment
        ground = self.terrain_manager.get_terrain_height(x.flatten(), y.flatten())
        ground = ground.reshape(x.shape)

        return base_pos[:, 2:3] - ground - self.offset


"""
DOF/Join observations
"""


@dataclass(kw_only=True, eq=False)
class entity_dofs_position(MdpFn):
    """
    The position of the entity's DOFs.

    Args:
        actuator_manager: The actuator manager for the robot/entity.
                          This bypasses the need for dofs_idx and entity parameters.
        action_manager: Read only the DOFs this action manager controls, such as just the legs
                        when another action manager drives the wheels. Takes the place of `actuator_manager`.
        entity: The entity to read DOFs from. Defaults to `env.robot`. This isn't necessary if `actuator_manager` is provided.
        dofs_idx: The indices of the DOFs to get the position of. This isn't necessary if `actuator_manager` is provided.

    Tags: joints
    """

    actuator_manager: ActuatorManager | None = None
    action_manager: BaseActionManager | None = None
    entity: RigidEntity | None = None
    dofs_idx: list[int] | None = None

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        if self.action_manager is not None:
            return self.action_manager.get_dofs_position()
        if self.actuator_manager is not None:
            return self.actuator_manager.get_dofs_position()
        entity: RigidEntity = self.entity if self.entity is not None else env.robot
        return entity.get_dofs_position(self.dofs_idx)


@dataclass(kw_only=True, eq=False)
class entity_dofs_velocity(MdpFn):
    """
    The velocity of the entity's DOFs.

    Args:
        actuator_manager: The actuator manager for the robot/entity.
                          This bypasses the need for dofs_idx and entity parameters.
        action_manager: Read only the DOFs this action manager controls, such as just the legs
                        when another action manager drives the wheels. Takes the place of `actuator_manager`.
        entity: The entity to read DOFs from. Defaults to `env.robot`. This isn't necessary if `actuator_manager` is provided.
        dofs_idx: The indices of the DOFs to get the velocity of. This isn't necessary if `actuator_manager` is provided.

    Tags: joints
    """

    actuator_manager: ActuatorManager | None = None
    action_manager: BaseActionManager | None = None
    entity: RigidEntity | None = None
    dofs_idx: list[int] | None = None

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        if self.action_manager is not None:
            return self.action_manager.get_dofs_velocity()
        if self.actuator_manager is not None:
            return self.actuator_manager.get_dofs_velocity()
        entity: RigidEntity = self.entity if self.entity is not None else env.robot
        return entity.get_dofs_velocity(self.dofs_idx)


@dataclass(kw_only=True, eq=False)
class entity_dofs_force(MdpFn):
    """
    The DOF's force being experienced.

    Genesis >= 1.5 reports no force after a reset, in any environment, until the next
    step. The `actuator_manager` saves the force of each step, so pass it on Genesis >= 1.5.

    Args:
        actuator_manager: The actuator manager for the robot/entity.
                          This bypasses the need for dofs_idx and entity parameters.
        action_manager: Read only the DOFs this action manager controls, such as just the legs
                        when another action manager drives the wheels. Takes the place of `actuator_manager`.
        entity: The entity to read DOFs from. Defaults to `env.robot`. This isn't necessary if `actuator_manager` is provided.
        dofs_idx: The indices of the DOFs to get the force of. This isn't necessary if `actuator_manager` is provided.
        clip_to_max_force: Clip the force to the maximum force defined in the `actuator_manager`.

    Tags: joints, energy
    """

    actuator_manager: ActuatorManager | None = None
    action_manager: BaseActionManager | None = None
    entity: RigidEntity | None = None
    dofs_idx: list[int] | None = None
    clip_to_max_force: bool = False

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        if self.action_manager is not None:
            return self.action_manager.get_dofs_force(
                clip_to_max_force=self.clip_to_max_force
            )
        if self.actuator_manager is not None:
            return self.actuator_manager.get_dofs_force(
                clip_to_max_force=self.clip_to_max_force
            )
        entity: RigidEntity = self.entity if self.entity is not None else env.robot
        force = entity.get_dofs_force(self.dofs_idx)
        if force is None:
            raise RuntimeError(
                "entity_dofs_force needs an actuator_manager on Genesis >= 1.5, which "
                "reports no DOF force after a reset, until the next step."
            )
        return force


@dataclass(kw_only=True, eq=False)
class dof_power(MdpFn):
    """
    The estimated electrical power of each motor, in watts.
    Shape ``(num_envs, num_dofs)``.

    The robot can't measure this directly, so it's best used as a privileged
    (critic-only) observation, which helps the critic predict an energy penalty.

    Args:
        power_monitor: The power monitor estimating the motor power.

    Tags: energy, joints
    """

    power_monitor: PowerMonitor

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        return self.power_monitor.dof_power


"""
Actions
"""


@dataclass(kw_only=True, eq=False)
class current_actions(MdpFn):
    """
    The most current step's raw actions.
    This is the raw actions from the current step, without the action delay_step,
    and before they've been processed and converted into their target values.

    Args:
        action_manager: The action manager to source actions from. If not provided,
                        all actions are read from `env.actions`.

    Tags: smoothness
    """

    action_manager: BaseActionManager | None = None

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        if self.action_manager is not None:
            return self.action_manager.raw_actions
        if env.actions is None:
            return torch.zeros((env.num_envs, env.num_actions), device=gs.device)
        return env.actions


"""
Commands
"""


@dataclass(kw_only=True, eq=False)
class command(MdpFn):
    """
    The command the policy is asked to follow, like a target velocity or pose, from a
    command manager. The same as passing the manager's own ``observation`` method.

    Args:
        command_manager: The command manager, such as a VelocityCommandManager or Pose2dCommand.

    Tags: commands
    """

    command_manager: CommandManager

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        return self.command_manager.observation(env)


"""
Contacts
"""


@dataclass(kw_only=True, eq=False)
class contact_force(MdpFn):
    """
    Returns the vector norm contact force at each contact point.
    Shape ``(num_envs, num_contacts)``.

    Args:
        contact_manager: The contact manager to check for contact

    Tags: contact
    """

    contact_manager: ContactManager

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        contacts = self.contact_manager.contacts
        assert contacts is not None, "contact_manager has not been built"
        return torch.norm(contacts, dim=-1)


@dataclass(kw_only=True, eq=False)
class has_contact(MdpFn):
    """
    Return 1 (true) or 0 (false) for each link in the contact manager that meets the contact threshold.

    Args:
        contact_manager: The contact manager to check for contact
        threshold: The minimum force necessary for contact detection (default: 1.0)

    Tags: contact
    """

    contact_manager: ContactManager
    threshold: float = 1.0

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        contacts = self.contact_manager.contacts
        assert contacts is not None, "contact_manager has not been built"
        in_contact = contacts.norm(dim=-1) > self.threshold
        return in_contact.float()
