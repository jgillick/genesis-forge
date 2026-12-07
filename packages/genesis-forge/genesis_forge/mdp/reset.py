from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, cast

import genesis as gs
import torch
from genesis.utils.geom import (
    xyz_to_quat,
)

from genesis_forge.genesis_env import GenesisEnv
from genesis_forge.managers import ResetMdpFn
from genesis_forge.managers.terrain_manager import SubterrainSelection, TerrainManager
from genesis_forge.utils import links_by_name_pattern

if TYPE_CHECKING:
    from genesis.engine.entities import RigidEntity


XYZRotation = dict[Literal["x", "y", "z"], float | tuple[float, float]]
"""
A type that defines the rotation around the X/Y/Z axes.
The value can either be a distinct value, or a tuple of (min, max) values to randomize within.
"""


@dataclass(kw_only=True, eq=False)
class zero_all_dofs_velocity(ResetMdpFn):
    """
    Zero the velocity of all dofs of the entity.
    """

    def __call__(self, env: GenesisEnv, entity: RigidEntity, envs_idx: torch.Tensor):
        entity.zero_all_dofs_velocity(envs_idx)


@dataclass(kw_only=True, eq=False)
class set_rotation(ResetMdpFn):
    """
    Set the entity's rotation in either absolute or randomized euler angles.
    If the x/y/z value is a tuple (for example: `(0, 2 * math.pi)`), the rotation will be randomized within that radian range.

    Args:
        x: The x angle or range to set the rotation to.
        y: The y angle or range to set the rotation to.
        z: The z angle or range to set the rotation to.
    """

    x: float | tuple[float, float] = 0
    y: float | tuple[float, float] = 0
    z: float | tuple[float, float] = 0

    def __call__(self, env: GenesisEnv, entity: RigidEntity, envs_idx: torch.Tensor):
        angle_buffer = torch.zeros((len(envs_idx), 3), device=gs.device)
        for axis, angle in enumerate((self.x, self.y, self.z)):
            if isinstance(angle, tuple):
                angle_buffer[:, axis].uniform_(*angle)
            else:
                angle_buffer[:, axis] = angle

        # Set angle as quat
        quat = xyz_to_quat(angle_buffer)
        entity.set_quat(quat, envs_idx=envs_idx)


@dataclass(kw_only=True, eq=False)
class position(ResetMdpFn):
    """
    Reset the entity to a fixed position and rotation.

    Args:
        position: The position to set the entity to. Defaults to the entity's initial
                  position, where it was placed when it was added to the scene.
        quat: The quaternion to set the entity to. Defaults to the entity's initial
              rotation.
        zero_velocity: Whether to zero the velocity of all the entity's dofs.
                       Defaults to True. This is a safety measure after a sudden change in entity pose.
    """

    position: tuple[float, float, float] | None = None
    quat: tuple[float, float, float, float] | None = None
    zero_velocity: bool = True

    def build(self):
        # Cache the initial position/quaternion of the entity,
        # in case either arg is ever set to None before or during training.
        if not hasattr(self, "_initial_pos"):
            self._initial_pos = self.entity.get_pos().clone()
            self._initial_quat = self.entity.get_quat().clone()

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

    def __call__(self, env: GenesisEnv, entity: RigidEntity, envs_idx: torch.Tensor):
        entity.set_pos(
            self.reset_pos[envs_idx],
            envs_idx=envs_idx,
            zero_velocity=self.zero_velocity,
        )
        entity.set_quat(
            self.reset_quat[envs_idx],
            envs_idx=envs_idx,
            zero_velocity=self.zero_velocity,
        )


@dataclass(kw_only=True, eq=False)
class randomize_terrain_position(ResetMdpFn):
    """
    Place the entity in a random position on the terrain for each environment.

    Args:
        terrain_manager: The terrain manager to use to generate the random position.
        height_offset: The height offset to add to the random position.
        subterrain: The subterrain(s) to place the entity on. Any of:

            - ``None``: anywhere on the whole terrain.
            - ``"flat"``: that subterrain.
            - ``["flat", "rough"]``: a random choice per environment.
            - A long tensor in the shape ``(num_envs,)`` holding each environment's
                subterrain index (see :meth:`TerrainManager.index`).
            - A callable, with no arguments, that returns any of the above.
                It is called on every reset.

            Names are checked when the environment is built.
            The subterrain each environment lands on is recorded in
            :attr:`TerrainManager.env_subterrain`.
        usable_ratio: How much of the subterrain area to place the entity in, centered.
                      For example, 0.5 keeps the entity out of the outer quarter on each side.
        rotation: The X/Y/Z rotation to set the entity to. Defaults to a random rotation around the z-axis.
                  Set to None to not set a rotation.
        zero_velocity: Whether to zero the velocity of all the entity's dofs.
                       Defaults to True. This is a safety measure after a sudden change in entity pose.
    """

    terrain_manager: TerrainManager
    height_offset: float = 0.1e-3
    subterrain: SubterrainSelection | Callable[[], SubterrainSelection] = None
    usable_ratio: float = 0.5
    rotation: XYZRotation | None = field(
        default_factory=lambda: {"z": (0, 2 * math.pi)}
    )
    zero_velocity: bool = True

    def build(self):
        """
        Check the subterrain selection, and initialize the buffers
        """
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

        if isinstance(x, tuple):
            self._rotation_buffer[envs_idx, 0] = torch.empty(
                n_envs, device=gs.device
            ).uniform_(*x)
        if isinstance(y, tuple):
            self._rotation_buffer[envs_idx, 1] = torch.empty(
                n_envs, device=gs.device
            ).uniform_(*y)
        if isinstance(z, tuple):
            self._rotation_buffer[envs_idx, 2] = torch.empty(
                n_envs, device=gs.device
            ).uniform_(*z)

        # Set angle as quat
        self._quat_buffer[envs_idx] = cast(
            torch.Tensor, xyz_to_quat(self._rotation_buffer[envs_idx])
        )

    def __call__(self, env: GenesisEnv, entity: RigidEntity, envs_idx: torch.Tensor):
        # Get the subterrain
        subterrain = self.subterrain
        if callable(subterrain):
            subterrain = subterrain()

        # Randomize positions on the terrain
        pos = self.terrain_manager.generate_random_env_pos(
            envs_idx=envs_idx,
            subterrain=subterrain,
            usable_ratio=self.usable_ratio,
            height_offset=self.height_offset,
        )
        entity.set_pos(pos, envs_idx=envs_idx, zero_velocity=self.zero_velocity)

        # Rotation
        if self.rotation is not None:
            self._define_quat(envs_idx, self.rotation)
            entity.set_quat(
                self._quat_buffer[envs_idx],
                envs_idx=envs_idx,
                zero_velocity=self.zero_velocity,
            )


@dataclass(kw_only=True, eq=False)
class randomize_annulus_position(ResetMdpFn):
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
    """

    radius_range: tuple[float, float]
    center: tuple[float, float] = (0.0, 0.0)
    z: float = 0.0
    rotation: XYZRotation | None = field(
        default_factory=lambda: {"z": (0, 2 * math.pi)}
    )
    zero_velocity: bool = True

    def build(self):
        self._pos_buffer = torch.zeros(
            (self.env.num_envs, 3), device=gs.device, dtype=gs.tc_float
        )
        self._rotation_buffer = torch.zeros(
            (self.env.num_envs, 3), device=gs.device, dtype=gs.tc_float
        )
        self._quat_buffer = torch.zeros(
            (self.env.num_envs, 4), device=gs.device, dtype=gs.tc_float
        )

    def __call__(self, env: GenesisEnv, entity: RigidEntity, envs_idx: torch.Tensor):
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
        entity.set_pos(
            self._pos_buffer[envs_idx],
            envs_idx=envs_idx,
            zero_velocity=self.zero_velocity,
        )

        # Rotation
        if self.rotation is not None:
            x = self.rotation.get("x", 0)
            y = self.rotation.get("y", 0)
            z = self.rotation.get("z", 0)
            if isinstance(x, tuple):
                self._rotation_buffer[envs_idx, 0] = torch.empty(
                    n_envs, device=gs.device
                ).uniform_(*x)
            if isinstance(y, tuple):
                self._rotation_buffer[envs_idx, 1] = torch.empty(
                    n_envs, device=gs.device
                ).uniform_(*y)
            if isinstance(z, tuple):
                self._rotation_buffer[envs_idx, 2] = torch.empty(
                    n_envs, device=gs.device
                ).uniform_(*z)
            self._quat_buffer[envs_idx] = cast(
                torch.Tensor, xyz_to_quat(self._rotation_buffer[envs_idx])
            )
            entity.set_quat(
                self._quat_buffer[envs_idx],
                envs_idx=envs_idx,
                zero_velocity=self.zero_velocity,
            )


@dataclass(kw_only=True, eq=False)
class randomize_link_mass_shift(ResetMdpFn):
    """
    Randomly add/subtract mass to one or more links of the entity.
    This picks a random value from `mass_range` and adds it to the link's original mass for each environment.

    genesis-world >= 1.4 requires your scene to be built with `RigidOptions(batch_links_info=True)`.
    (See the [domain randomization example](https://github.com/jgillick/genesis-forge/blob/main/examples/domain_randomization/environment.py))

    Changing the mass is slow, whether for one environment or all of them, so calling this on
    every reset can slow down training. Set `min_step_count_between_reset` to change it less often.

    See:
        https://genesis-world.readthedocs.io/en/latest/api_reference/engine/entity/rigid_entity/rigid_entity.html#genesis.engine.entities.rigid_entity.rigid_entity.RigidEntity.set_links_mass

    Args:
        link_name: The name, or regex pattern, of the link(s) to set the mass for.
                   Can also be a list of names/patterns to target multiple sets of links.
        mass_range: The range of the mass that will be added or subtracted from the link(s) on each reset.
        min_step_count_between_reset: Skip a reset if the mass was changed fewer than this many steps ago
                                      (default 0, change it on every reset). Environments reset during a
                                      skipped call keep their previous random mass.
    """

    link_name: str | list[str]
    mass_range: tuple[float, float]
    min_step_count_between_reset: int = 0

    def build(self):
        if (
            not isinstance(self.min_step_count_between_reset, int)
            or self.min_step_count_between_reset < 0
        ):
            raise ValueError(
                f"min_step_count_between_reset must be an int >= 0, got {self.min_step_count_between_reset!r}"
            )
        # Kept across rebuilds, so a param change doesn't cause an early call
        if not hasattr(self, "_last_call_step"):
            self._last_call_step = None

        self._links_idx_local = []
        if self.link_name is None:
            return
        link_names = (
            [self.link_name] if isinstance(self.link_name, str) else self.link_name
        )
        for name in link_names:
            links = links_by_name_pattern(self.entity, name)
            if len(links) == 0:
                raise ValueError(f"No links found with name/pattern '{name}'")
            self._links_idx_local.extend(link.idx_local for link in links)

        self._use_mass_shift = hasattr(self.entity, "set_mass_shift")
        if not self._use_mass_shift:
            if not self.entity.solver.is_links_info_batched:
                raise ValueError(
                    "randomize_link_mass_shift requires the scene to be created with "
                    "gs.options.RigidOptions(batch_links_info=True) on this version of genesis-world."
                )
            # Save the original masses, so shifts stay relative to them instead of accumulating
            # across resets. Kept across rebuilds since the masses at a rebuild may
            # already be shifted.
            if not hasattr(self, "_base_mass"):
                mass = self.entity.get_links_mass(links_idx_local=self._links_idx_local)
                self._base_mass = mass[0] if mass.dim() == 2 else mass

    def __call__(self, env: GenesisEnv, entity: RigidEntity, envs_idx: torch.Tensor):
        # Skip if the mass was changed too recently
        if (
            self._last_call_step is not None
            and env.step_count - self._last_call_step
            < self.min_step_count_between_reset
        ):
            return
        self._last_call_step = env.step_count

        # Randomize mass
        mass_shift = torch.empty(
            (len(envs_idx), len(self._links_idx_local)), device=gs.device
        ).uniform_(*self.mass_range)

        # Set mass on entity
        if self._use_mass_shift:
            entity.set_mass_shift(
                mass_shift,
                links_idx_local=self._links_idx_local,
                envs_idx=envs_idx,
            )
        else:
            entity.set_links_mass(
                self._base_mass + mass_shift,
                links_idx_local=self._links_idx_local,
                envs_idx=envs_idx,
            )
