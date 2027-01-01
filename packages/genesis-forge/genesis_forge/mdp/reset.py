from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, cast

import genesis as gs
import torch
from deprecated import deprecated
from genesis.utils.geom import (
    xyz_to_quat,
)

from genesis_forge.genesis_env import GenesisEnv
from genesis_forge.managers import EventMdpFn
from genesis_forge.managers.terrain_manager import SubterrainSelection, TerrainManager
from genesis_forge.mdp.randomize import link_mass_shift as _link_mass_shift

if TYPE_CHECKING:
    from genesis.engine.entities import RigidEntity


XYZRotation = dict[Literal["x", "y", "z"], float | tuple[float, float]]
"""
A type that defines the rotation around the X/Y/Z axes.
The value can either be a distinct value, or a tuple of (min, max) values to randomize within.
"""

XYZOffset = dict[Literal["x", "y", "z"], float | tuple[float, float]]
"""
A type that defines a translation along the X/Y/Z axes.
The value can either be a distinct value, or a tuple of (min, max) values to randomize within.
An axis that is left out is 0.
"""


@dataclass(kw_only=True, eq=False)
class zero_all_dofs_velocity(EventMdpFn):
    """
    Zero the velocity of all dofs of the entity.

    Args:
        entity: The entity to act on. Defaults to ``env.robot``.

    Tags: joints
    """

    entity: RigidEntity | None = None

    def build(self):
        self._entity = self.resolve_entity(self.entity)

    def __call__(self, env: GenesisEnv, envs_idx: torch.Tensor):
        self._entity.zero_all_dofs_velocity(envs_idx)


@dataclass(kw_only=True, eq=False)
class set_rotation(EventMdpFn):
    """
    Set the entity's rotation in either absolute or randomized euler angles.
    If the x/y/z value is a tuple (for example: `(0, 2 * math.pi)`), the rotation will be randomized within that radian range.

    Args:
        x: The x angle or range to set the rotation to.
        y: The y angle or range to set the rotation to.
        z: The z angle or range to set the rotation to.
        entity: The entity to act on. Defaults to ``env.robot``.

    Tags: randomization, posture
    """

    x: float | tuple[float, float] = 0
    y: float | tuple[float, float] = 0
    z: float | tuple[float, float] = 0
    entity: RigidEntity | None = None

    def build(self):
        self._entity = self.resolve_entity(self.entity)

    def __call__(self, env: GenesisEnv, envs_idx: torch.Tensor):
        angle_buffer = torch.zeros((len(envs_idx), 3), device=gs.device)
        for axis, angle in enumerate((self.x, self.y, self.z)):
            if isinstance(angle, (tuple, list)):
                angle_buffer[:, axis].uniform_(*angle)
            else:
                angle_buffer[:, axis] = angle

        # Set angle as quat
        quat = xyz_to_quat(angle_buffer)
        self._entity.set_quat(quat, envs_idx=envs_idx)


@dataclass(kw_only=True, eq=False)
class position(EventMdpFn):
    """
    Reset the entity to a fixed position and rotation.

    Args:
        position: The position to set the entity to. Defaults to the entity's initial
                  position, where it was placed when it was added to the scene.
        quat: The quaternion to set the entity to. Defaults to the entity's initial
              rotation.
        zero_velocity: Whether to zero the velocity of all the entity's dofs.
                       Defaults to True. This is a safety measure after a sudden change in entity pose.
        entity: The entity to act on. Defaults to ``env.robot``.

    Tags: navigation
    """

    position: tuple[float, float, float] | None = None
    quat: tuple[float, float, float, float] | None = None
    zero_velocity: bool = True
    entity: RigidEntity | None = None

    def build(self):
        self._entity = self.resolve_entity(self.entity)
        # Where the entity was placed when it was added to the scene, for a position or
        # quat left as None. Read once: by a later rebuild a reset has already moved the
        # entity, so it is only read again when the entity itself changes.
        if getattr(self, "_initial_pose_of", None) is not self._entity:
            self._initial_pos = self._entity.get_pos().clone()
            self._initial_quat = self._entity.get_quat().clone()
            self._initial_pose_of = self._entity

        num_envs = self.env.num_envs
        self.reset_pos = self._initial_pos
        if self.position is not None:
            self.reset_pos = torch.tensor(
                self.position, device=gs.device, dtype=gs.tc_float
            ).repeat(num_envs, 1)
        self.reset_quat = self._initial_quat
        if self.quat is not None:
            self.reset_quat = torch.tensor(
                self.quat, device=gs.device, dtype=gs.tc_float
            ).repeat(num_envs, 1)

    def __call__(self, env: GenesisEnv, envs_idx: torch.Tensor):
        self._entity.set_pos(
            self.reset_pos[envs_idx],
            envs_idx=envs_idx,
            zero_velocity=self.zero_velocity,
        )
        self._entity.set_quat(
            self.reset_quat[envs_idx],
            envs_idx=envs_idx,
            zero_velocity=self.zero_velocity,
        )


@dataclass(kw_only=True, eq=False)
class TerrainPlacementEventMdpFn(EventMdpFn):
    """
    Base class for an event that places the entity on the terrain, like `subterrain_center`.

    It chooses the subterrain and sets the rotation. All you add is ``generate_positions()``,
    which returns where to place the entity.

    Example - Place the entity one meter from the center::

        @dataclass(kw_only=True, eq=False)
        class beside_center(TerrainPlacementEventMdpFn):
            def generate_positions(self, envs_idx, subterrain):
                pos = self.terrain_manager.generate_center_env_pos(
                    envs_idx=envs_idx,
                    subterrain=subterrain,
                    height_offset=self.height_offset,
                )
                pos[:, 0] += 1.0
                return pos
    """

    terrain_manager: TerrainManager
    subterrain: SubterrainSelection | Callable[[], SubterrainSelection] = None
    height_offset: float = 0.1e-3
    rotation: XYZRotation | None = field(
        default_factory=lambda: {"z": (0, 2 * math.pi)}
    )
    zero_velocity: bool = True
    entity: RigidEntity | None = None

    def build(self):
        """
        Check the subterrain selection, and initialize the buffers
        """
        self._entity = self.resolve_entity(self.entity)
        if not callable(self.subterrain):
            num = (
                self.env.num_envs if isinstance(self.subterrain, torch.Tensor) else None
            )
            self.terrain_manager.validate_selection(self.subterrain, num)

        self._rotation_buffer = torch.zeros(
            (self.env.num_envs, 3), device=gs.device, dtype=gs.tc_float
        )
        self._quat_buffer = torch.zeros(
            (self.env.num_envs, 4), device=gs.device, dtype=gs.tc_float
        )

    def _define_quat(self, envs_idx: torch.Tensor, rotation: XYZRotation):
        """
        Set the rotation quaternion for the given environment ids.
        """
        x = rotation.get("x", 0)
        y = rotation.get("y", 0)
        z = rotation.get("z", 0)
        n_envs = len(envs_idx)

        if isinstance(x, (tuple, list)):
            self._rotation_buffer[envs_idx, 0] = torch.empty(
                n_envs, device=gs.device
            ).uniform_(*x)
        if isinstance(y, (tuple, list)):
            self._rotation_buffer[envs_idx, 1] = torch.empty(
                n_envs, device=gs.device
            ).uniform_(*y)
        if isinstance(z, (tuple, list)):
            self._rotation_buffer[envs_idx, 2] = torch.empty(
                n_envs, device=gs.device
            ).uniform_(*z)

        # Set angle as quat
        self._quat_buffer[envs_idx] = cast(
            torch.Tensor, xyz_to_quat(self._rotation_buffer[envs_idx])
        )

    def generate_positions(
        self, envs_idx: torch.Tensor, subterrain: SubterrainSelection
    ) -> torch.Tensor:
        """Return the position to place the entity at, for each of these environments."""
        raise NotImplementedError

    def __call__(self, env: GenesisEnv, envs_idx: torch.Tensor):
        # Get the subterrain
        subterrain = self.subterrain
        if callable(subterrain):
            subterrain = subterrain()

        pos = self.generate_positions(envs_idx, subterrain)
        self._entity.set_pos(pos, envs_idx=envs_idx, zero_velocity=self.zero_velocity)

        # Rotation
        if self.rotation is not None:
            self._define_quat(envs_idx, self.rotation)
            self._entity.set_quat(
                self._quat_buffer[envs_idx],
                envs_idx=envs_idx,
                zero_velocity=self.zero_velocity,
            )


@dataclass(kw_only=True, eq=False)
class randomize_terrain_position(TerrainPlacementEventMdpFn):
    """
    Place the entity in a random position on the terrain for each environment.

    Args:
        terrain_manager: The terrain manager to use to generate the random position.
        subterrain: The subterrain(s) to place the entity on. Any of:

            - ``None``: anywhere on the whole terrain.
            - ``"flat"``: that subterrain.
            - ``["flat", "rough"]``: a random choice per environment.
            - A long tensor in the shape ``(num_envs,)`` holding each environment's
                subterrain index (see `TerrainManager.index`).
            - A callable, with no arguments, that returns any of the above.
                It is called on every reset.

            Names are checked when the environment is built.
            The subterrain each environment lands on is recorded in
            `TerrainManager.env_subterrain`.
        usable_ratio: How much of the subterrain area to place the entity in, centered.
                      For example, 0.5 keeps the entity out of the outer quarter on each side.
        height_offset: The height offset to add to the random position.
        rotation: The X/Y/Z rotation to set the entity to. Defaults to a random rotation around the z-axis.
                  Set to None to not set a rotation.
        zero_velocity: Whether to zero the velocity of all the entity's dofs.
                       Defaults to True. This is a safety measure after a sudden change in entity pose.
        entity: The entity to act on. Defaults to ``env.robot``.

    Tags: randomization, navigation, terrain
    """

    usable_ratio: float = 0.5

    def generate_positions(
        self, envs_idx: torch.Tensor, subterrain: SubterrainSelection
    ) -> torch.Tensor:
        return self.terrain_manager.generate_random_env_pos(
            envs_idx=envs_idx,
            subterrain=subterrain,
            usable_ratio=self.usable_ratio,
            height_offset=self.height_offset,
        )


@dataclass(kw_only=True, eq=False)
class subterrain_center(TerrainPlacementEventMdpFn):
    """
    Place the entity at the center of a subterrain for each environment.

    The center is as far as a robot can be from every edge, and on the pyramid stairs and
    slopes it's the flat platform. Use `randomize_terrain_position` to spread robots across
    the subterrain instead.

    Args:
        terrain_manager: The terrain manager to place the entity with.
        subterrain: The subterrain(s) to place the entity on. Any of:

            - ``None``: the center of the whole terrain.
            - ``"flat"``: that subterrain.
            - ``["flat", "rough"]``: a random choice per environment.
            - A long tensor in the shape ``(num_envs,)`` holding each environment's
                subterrain index (see `TerrainManager.index`).
            - A callable, with no arguments, that returns any of the above.
                It is called on every reset.

            Names are checked when the environment is built.
            The subterrain each environment lands on is recorded in
            `TerrainManager.env_subterrain`.
        height_offset: The height above the terrain to place the entity at.
        rotation: The X/Y/Z rotation to set the entity to. Defaults to a random rotation around the z-axis.
                  Set to None to not set a rotation.
        zero_velocity: Whether to zero the velocity of all the entity's dofs.
                       Defaults to True. This is a safety measure after a sudden change in entity pose.
        entity: The entity to act on. Defaults to ``env.robot``.

    Example::

        self.event_manager = EventManager(
            self,
            on_reset={
                "position": {
                    "fn": reset.subterrain_center(
                        terrain_manager=self.terrain_manager,
                        subterrain="stairs",
                        height_offset=0.4,
                    ),
                },
            },
        )

    Tags: navigation, terrain
    """

    def generate_positions(
        self, envs_idx: torch.Tensor, subterrain: SubterrainSelection
    ) -> torch.Tensor:
        return self.terrain_manager.generate_center_env_pos(
            envs_idx=envs_idx,
            subterrain=subterrain,
            height_offset=self.height_offset,
        )


@dataclass(kw_only=True, eq=False)
class randomize_annulus_position(EventMdpFn):
    """
    Place the entity at a random position within a flat ring (annulus) around a center point.

    The minimum radius creates a keep-out zone, which is useful for scattering obstacles
    around a robot without dropping any of them on top of it. Positions are sampled
    uniformly by area, so they don't cluster near the center.

    Args:
        center: The X/Y center of the annulus, in the environment's local frame.
        radius_range: The (min, max) distance from the center to place the entity at.
        z: The height to place the entity at.
        rotation: The X/Y/Z rotation to set the entity to. Defaults to a random rotation around the z-axis.
                  Set to None to not set a rotation.
        zero_velocity: Whether to zero the velocity of all the entity's dofs.
                       Defaults to True. This is a safety measure after a sudden change in entity pose.
        entity: The entity to place. Defaults to ``env.robot``.

    Tags: randomization, navigation
    """

    radius_range: tuple[float, float]
    center: tuple[float, float] = (0.0, 0.0)
    z: float = 0.0
    rotation: XYZRotation | None = field(
        default_factory=lambda: {"z": (0, 2 * math.pi)}
    )
    zero_velocity: bool = True
    entity: RigidEntity | None = None

    def build(self):
        self._entity = self.resolve_entity(self.entity)
        self._pos_buffer = torch.zeros(
            (self.env.num_envs, 3), device=gs.device, dtype=gs.tc_float
        )
        self._rotation_buffer = torch.zeros(
            (self.env.num_envs, 3), device=gs.device, dtype=gs.tc_float
        )
        self._quat_buffer = torch.zeros(
            (self.env.num_envs, 4), device=gs.device, dtype=gs.tc_float
        )

    def __call__(self, env: GenesisEnv, envs_idx: torch.Tensor):
        n_envs = len(envs_idx)
        r_min, r_max = self.radius_range

        # Sample uniformly by area: r = sqrt(U(r_min^2, r_max^2))
        radius = (
            torch.empty(n_envs, device=gs.device).uniform_(r_min**2, r_max**2).sqrt()
        )
        theta = torch.empty(n_envs, device=gs.device).uniform_(0, 2 * math.pi)

        self._pos_buffer[envs_idx, 0] = self.center[0] + radius * torch.cos(theta)
        self._pos_buffer[envs_idx, 1] = self.center[1] + radius * torch.sin(theta)
        self._pos_buffer[envs_idx, 2] = self.z
        self._entity.set_pos(
            self._pos_buffer[envs_idx],
            envs_idx=envs_idx,
            zero_velocity=self.zero_velocity,
        )

        # Rotation
        if self.rotation is not None:
            x = self.rotation.get("x", 0)
            y = self.rotation.get("y", 0)
            z = self.rotation.get("z", 0)
            if isinstance(x, (tuple, list)):
                self._rotation_buffer[envs_idx, 0] = torch.empty(
                    n_envs, device=gs.device
                ).uniform_(*x)
            if isinstance(y, (tuple, list)):
                self._rotation_buffer[envs_idx, 1] = torch.empty(
                    n_envs, device=gs.device
                ).uniform_(*y)
            if isinstance(z, (tuple, list)):
                self._rotation_buffer[envs_idx, 2] = torch.empty(
                    n_envs, device=gs.device
                ).uniform_(*z)
            self._quat_buffer[envs_idx] = cast(
                torch.Tensor, xyz_to_quat(self._rotation_buffer[envs_idx])
            )
            self._entity.set_quat(
                self._quat_buffer[envs_idx],
                envs_idx=envs_idx,
                zero_velocity=self.zero_velocity,
            )


@dataclass(kw_only=True, eq=False)
class relative_position(EventMdpFn):
    """
    Place an entity at an offset from another entity's current position.

    This reads one entity and writes another, so it has to run after whatever sets the
    reference entity's pose. Reset events run in config order, so write this entry below
    the one that places the entity it reads.

    The offset is along the world axes, not the reference entity's heading, so a task
    that needs "half a metre in front of the robot" should set the robot's rotation from
    a known heading.

    Args:
        relative_to: The entity to measure from.
        offset: The X/Y/Z offset from that entity's position. A value can be a
                ``(min, max)`` tuple to randomize it per environment, and an axis that
                is left out is 0.
        entity: The entity to place. Defaults to ``env.robot``.
        zero_velocity: Whether to zero the velocity of all the entity's dofs.
                       Defaults to True. This is a safety measure after a sudden change
                       in entity pose.

    Example - put the ball in front of the duck that is about to kick it::

        EventManager(
            self,
            on_reset={
                "duck": {"fn": reset.position(entity=self.robot, position=(0.0, 0.0, 0.3))},
                "ball": {
                    "fn": reset.relative_position(
                        entity=self.ball,
                        relative_to=self.robot,
                        offset={"x": (0.25, 0.4), "y": (-0.1, 0.1), "z": 0.05},
                    ),
                },
            },
        )

    Tags: randomization, navigation
    """

    relative_to: RigidEntity
    offset: XYZOffset = field(default_factory=dict)
    entity: RigidEntity | None = None
    zero_velocity: bool = True

    def build(self):
        self._entity = self.resolve_entity(self.entity)
        if self.relative_to is None:
            raise ValueError(
                "relative_position needs a 'relative_to' entity to measure from"
            )
        self._pos_buffer = torch.zeros(
            (self.env.num_envs, 3), device=gs.device, dtype=gs.tc_float
        )

    def __call__(self, env: GenesisEnv, envs_idx: torch.Tensor):
        n_envs = len(envs_idx)
        base = self.relative_to.get_pos(envs_idx=envs_idx)

        for axis, name in enumerate(("x", "y", "z")):
            value = self.offset.get(name, 0.0)
            if isinstance(value, (tuple, list)):
                self._pos_buffer[envs_idx, axis] = torch.empty(
                    n_envs, device=gs.device
                ).uniform_(*value)
            else:
                self._pos_buffer[envs_idx, axis] = value

        self._entity.set_pos(
            base + self._pos_buffer[envs_idx],
            envs_idx=envs_idx,
            zero_velocity=self.zero_velocity,
        )


"""
Deprecated names
"""


@deprecated(
    reason="Use randomize.link_mass_shift, whose 'link_name' param is 'link_names'"
)
@dataclass(kw_only=True, eq=False)
class randomize_link_mass_shift(_link_mass_shift):
    """
    Deprecated: moved to `genesis_forge.mdp.randomize.link_mass_shift`, where
    ``link_name`` is ``link_names``. This takes either.

    Args:
        link_name: Deprecated. The old name for ``link_names``.

    Tags: randomization
    """

    link_name: str | list[str] | None = None

    def build(self):
        if self.link_name is not None:
            object.__setattr__(self, "link_names", self.link_name)
        elif self.link_names == ".*":
            # 'link_name' was required here, so leaving it out targeted no links. The
            # inherited default is every link, which would shift the whole robot's mass.
            raise ValueError(
                "randomize_link_mass_shift needs 'link_name'. To target every link, "
                "use randomize.link_mass_shift(link_names='.*')."
            )
        super().build()
