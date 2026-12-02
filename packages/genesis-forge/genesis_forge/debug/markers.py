"""
Debug markers: a shape drawn in each environment the scene renders, and moved each time
it's updated.

Every update takes one row per environment, in the environment's own coordinates, like
`entity.get_pos()`. The marker places each row in its environment, so there's no
environment offset to add.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import genesis as gs
import torch
import trimesh
from genesis.utils.geom import quat_to_R

from genesis_forge.meshes import flat_arc_arrow_mesh
from genesis_forge.utils import scene_rendered_envs_idx

from .mesh_batch import mesh_batch

if TYPE_CHECKING:
    from genesis_forge.genesis_env import GenesisEnv

    from .debug_visualizer import DebugVisualizer
    from .legacy import LegacyMeshBatch
    from .mesh_batch import MeshBatch

Color = tuple[float, float, float, float]
"""An RGBA color with components in the range [0, 1]"""

MIN_ARROW_LENGTH = 1e-4
"""Arrows shorter than this are hidden"""

SECTIONS = 36
"""The number of sides of round shapes, so they look round rather than blocky"""


class Marker:
    """
    Base class for a debug marker: a shape in each environment the scene renders.

    Args:
        env: The environment
        debug: Decides when the marker is drawn, and in which environments. Without one, the
               marker is drawn on every update, in every rendered environment.
    """

    def __init__(self, env: GenesisEnv, debug: DebugVisualizer | None = None):
        self.env = env
        self.debug = debug
        self._rows: torch.Tensor | None = None
        self._batches: list[MeshBatch | LegacyMeshBatch] = []

    def hide(self):
        """Hide the marker in every environment."""
        for batch in self._batches:
            batch.hide()

    def _rows_to_draw(
        self, visible: torch.Tensor | None, force: bool
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """
        The rendered environments, and which of them show the marker, or None when the
        marker shouldn't be drawn on this step.

        Args:
            visible: Which environments show the marker, shape (num_envs,), or None for all
            force: Draw now, even if this step isn't a scheduled render
        """
        if self.debug is not None and not self.debug.should_draw(force):
            return None
        scene = self.env.scene
        if not scene.is_built:
            return None
        if self._rows is None:
            rendered = scene_rendered_envs_idx(scene, self.env.num_envs)
            self._rows = torch.tensor(rendered, dtype=torch.long, device=gs.device)

        show = torch.ones(self.env.num_envs, dtype=torch.bool, device=gs.device)
        if visible is not None:
            show &= visible.to(gs.device, torch.bool)
        if self.debug is not None:
            show &= self.debug.envs_mask
        return self._rows, show[self._rows]

    def _batch(self, mesh: trimesh.Trimesh) -> MeshBatch | LegacyMeshBatch:
        """Draw a mesh in each rendered environment, as part of this marker"""
        assert self._rows is not None
        batch = mesh_batch(self.env, mesh, self._rows)
        self._batches.append(batch)
        return batch


class ArrowMarker(Marker):
    """
    An arrow in each environment, from a position along a vector. The arrowhead is sized from
    the shaft's radius, so it keeps its shape whatever the arrow's length.

    Args:
        env: The environment
        radius: The radius of the shaft
        color: The RGBA color
        debug: Decides when the marker is drawn, and in which environments

    Example::

        arrow = ArrowMarker(env, radius=0.01, color=(0.0, 1.0, 0.0, 1.0))
        arrow.update(robot.get_pos(), robot.get_vel())
    """

    HEAD_RADIUS_RATIO = 1.5
    """The radius of the arrowhead's base, relative to the shaft's radius"""

    HEAD_LENGTH_RATIO = 4.0
    """The length of the arrowhead, relative to the shaft's radius"""

    MAX_HEAD_FRACTION = 0.5
    """The arrowhead is never longer than this fraction of the arrow"""

    def __init__(
        self,
        env: GenesisEnv,
        radius: float = 0.01,
        color: Color = (1.0, 0.0, 0.0, 1.0),
        debug: DebugVisualizer | None = None,
    ):
        super().__init__(env, debug)
        self.radius = radius
        self.color = color
        self._shaft: MeshBatch | LegacyMeshBatch | None = None
        self._head: MeshBatch | LegacyMeshBatch | None = None

    def update(
        self,
        pos: torch.Tensor,
        vec: torch.Tensor,
        visible: torch.Tensor | None = None,
        force: bool = False,
    ):
        """
        Move the arrows. An arrow with a zero vector is hidden.

        Args:
            pos: The start of the arrow, shape (num_envs, 3)
            vec: The arrow's direction and length, shape (num_envs, 3)
            visible: Which environments show the arrow, shape (num_envs,), or None for all
            force: Draw now, even if this step isn't a scheduled render
        """
        drawn = self._rows_to_draw(visible, force)
        if drawn is None:
            return
        rows, show = drawn
        if self._shaft is None or self._head is None:
            self._shaft, self._head = (
                self._batch(self._shaft_mesh()),
                self._batch(self._head_mesh()),
            )

        pos = pos[rows].to(gs.device, gs.tc_float)
        vec = vec[rows].to(gs.device, gs.tc_float)
        length = torch.linalg.norm(vec, dim=-1, keepdim=True)
        show &= length[:, 0] > MIN_ARROW_LENGTH
        direction = vec / length.clamp(min=MIN_ARROW_LENGTH)
        x_axis, y_axis = self._perpendicular_axes(direction)

        # The shaft is a cylinder of length 1 stretched along the arrow, and the head sits at
        # the end of the shaft. Only a short arrow shortens its head.
        full_head_length = self.radius * self.HEAD_LENGTH_RATIO
        head_length = torch.clamp(length * self.MAX_HEAD_FRACTION, max=full_head_length)
        shaft_length = length - head_length

        shaft = torch.eye(4, dtype=gs.tc_float, device=gs.device).repeat(
            len(rows), 1, 1
        )
        shaft[:, :3, 0], shaft[:, :3, 1] = x_axis, y_axis
        shaft[:, :3, 2] = direction * shaft_length
        shaft[:, :3, 3] = pos
        head = shaft.clone()
        head[:, :3, 2] = direction * head_length / full_head_length
        head[:, :3, 3] = pos + direction * shaft_length

        self._shaft.set(shaft, show & (shaft_length[:, 0] > 0.0))
        self._head.set(head, show)

    def _shaft_mesh(self) -> trimesh.Trimesh:
        """A cylinder of length 1 along +Z, with its base at the origin"""
        shaft = trimesh.creation.cylinder(
            radius=self.radius, height=1.0, sections=SECTIONS
        )
        shaft.apply_translation((0.0, 0.0, 0.5))
        return _colored(shaft, self.color)

    def _head_mesh(self) -> trimesh.Trimesh:
        """A cone along +Z, with its base at the origin"""
        head = trimesh.creation.cone(
            radius=self.radius * self.HEAD_RADIUS_RATIO,
            height=self.radius * self.HEAD_LENGTH_RATIO,
            sections=SECTIONS,
        )
        return _colored(head, self.color)

    @staticmethod
    def _perpendicular_axes(
        direction: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Two axes that make a right-handed frame with `direction` as its Z axis. They come from
        the cross product with whichever world axis is farthest from the direction.
        """
        z_up = torch.tensor((0.0, 0.0, 1.0), dtype=gs.tc_float, device=gs.device)
        x_up = torch.tensor((1.0, 0.0, 0.0), dtype=gs.tc_float, device=gs.device)
        helper = torch.where(direction[:, 2:].abs() < 0.9, z_up, x_up)
        x_axis = torch.linalg.cross(helper, direction)
        x_axis = x_axis / torch.linalg.norm(x_axis, dim=-1, keepdim=True)
        return x_axis, torch.linalg.cross(direction, x_axis)


class ArcMarker(Marker):
    """
    A flat arc around the vertical axis in each environment, with an arrowhead at its end.
    It's good for showing a turn, like a yaw rate.

    Each arc is rounded to one of `steps` lengths in each direction. Each length is a mesh
    built the first time it's needed, and only the lengths in use are moved on an update.

    Args:
        env: The environment
        radius: The radius of the arc, measured to the center of the band
        max_sweep: The longest sweep, in radians. Longer sweeps are drawn at this length.
        width: The radial width of the band
        thickness: The vertical thickness of the band
        color: The RGBA color
        steps: The number of arc lengths in each direction
        min_sweep: Sweeps shorter than this, in radians, are too small to see, so are hidden
        debug: Decides when the marker is drawn, and in which environments

    Example::

        arc = ArcMarker(env, radius=0.3, max_sweep=math.radians(45))
        arc.update(robot.get_pos(), sweep=robot.get_ang()[:, 2] * 0.5)
    """

    def __init__(
        self,
        env: GenesisEnv,
        radius: float,
        max_sweep: float,
        width: float = 0.03,
        thickness: float = 0.0025,
        color: Color = (1.0, 0.0, 0.0, 1.0),
        steps: int = 8,
        min_sweep: float = 0.05,
        debug: DebugVisualizer | None = None,
    ):
        super().__init__(env, debug)
        self.radius = radius
        self.max_sweep = max_sweep
        self.width = width
        self.thickness = thickness
        self.color = color
        self.steps = steps
        self.min_sweep = min_sweep
        self._arcs: dict[int, MeshBatch | LegacyMeshBatch] = {}
        self._active: set[int] = set()

    def update(
        self,
        pos: torch.Tensor,
        sweep: torch.Tensor,
        start_angle: torch.Tensor | None = None,
        visible: torch.Tensor | None = None,
        force: bool = False,
    ):
        """
        Move the arcs.

        Args:
            pos: The center of the arc, shape (num_envs, 3)
            sweep: The angle the arc sweeps through, in radians, shape (num_envs,). Positive
                   sweeps counter-clockwise, seen from above, and negative clockwise.
            start_angle: The angle the arc starts from, in radians from the +X axis, shape
                         (num_envs,). Defaults to 0.
            visible: Which environments show the arc, shape (num_envs,), or None for all
            force: Draw now, even if this step isn't a scheduled render
        """
        drawn = self._rows_to_draw(visible, force)
        if drawn is None:
            return
        rows, show = drawn

        # The signed number of the arc length closest to each sweep, or 0 for no arc
        sweep = sweep[rows].to(gs.device, gs.tc_float)
        sweep = sweep.clamp(-self.max_sweep, self.max_sweep)
        steps = torch.round(sweep.abs() / self.max_sweep * self.steps).clamp(min=1)
        steps = steps * torch.sign(sweep)
        steps[(sweep.abs() < self.min_sweep) | ~show] = 0

        T = torch.eye(4, dtype=gs.tc_float, device=gs.device).repeat(len(rows), 1, 1)
        if start_angle is not None:
            angle = start_angle[rows].to(gs.device, gs.tc_float)
            cos, sin = torch.cos(angle), torch.sin(angle)
            T[:, 0, 0], T[:, 0, 1] = cos, -sin
            T[:, 1, 0], T[:, 1, 1] = sin, cos
        T[:, :3, 3] = pos[rows].to(gs.device, gs.tc_float)

        # Only move the arcs shown now, and those shown before, which are hidden
        active = {int(step) for step in steps.unique().tolist()} - {0}
        for step in active | self._active:
            self._arc(step).set(T, steps == step)
        self._active = active

    def hide(self):
        super().hide()
        self._active = set()

    def _arc(self, step: int) -> MeshBatch | LegacyMeshBatch:
        """The arc of a signed length number, built the first time it's needed"""
        if step not in self._arcs:
            mesh = flat_arc_arrow_mesh(
                (0.0, 0.0, 0.0),
                self.radius,
                self.max_sweep * step / self.steps,
                self.width,
                self.thickness,
                color=self.color,
            )
            self._arcs[step] = self._batch(mesh)
        return self._arcs[step]


class _PoseMarker(Marker):
    """A mesh placed by a position and orientation in each environment"""

    def __init__(self, env: GenesisEnv, debug: DebugVisualizer | None = None):
        super().__init__(env, debug)
        self._mesh_batch: MeshBatch | LegacyMeshBatch | None = None

    def update(
        self,
        pos: torch.Tensor,
        quat: torch.Tensor | None = None,
        visible: torch.Tensor | None = None,
        force: bool = False,
    ):
        """
        Move the marker.

        Args:
            pos: The marker's position, shape (num_envs, 3)
            quat: The marker's orientation, shape (num_envs, 4), or None to keep it unrotated
            visible: Which environments show the marker, shape (num_envs,), or None for all
            force: Draw now, even if this step isn't a scheduled render
        """
        drawn = self._rows_to_draw(visible, force)
        if drawn is None:
            return
        rows, show = drawn
        if self._mesh_batch is None:
            self._mesh_batch = self._batch(self._mesh())

        T = torch.eye(4, dtype=gs.tc_float, device=gs.device).repeat(len(rows), 1, 1)
        if quat is not None:
            T[:, :3, :3] = quat_to_R(quat[rows].to(gs.device, gs.tc_float))
        T[:, :3, 3] = pos[rows].to(gs.device, gs.tc_float)
        self._mesh_batch.set(T, show)

    def _mesh(self) -> trimesh.Trimesh:
        """The marker's mesh, built around its own origin"""
        raise NotImplementedError


class SphereMarker(_PoseMarker):
    """
    A sphere in each environment.

    Args:
        env: The environment
        radius: The radius of the sphere
        color: The RGBA color
        debug: Decides when the marker is drawn, and in which environments

    Example::

        goal = SphereMarker(env, radius=0.05, color=(1.0, 0.0, 0.0, 1.0))
        goal.update(goal_pos)
    """

    def __init__(
        self,
        env: GenesisEnv,
        radius: float = 0.05,
        color: Color = (1.0, 0.0, 0.0, 1.0),
        debug: DebugVisualizer | None = None,
    ):
        super().__init__(env, debug)
        self.radius = radius
        self.color = color

    def _mesh(self) -> trimesh.Trimesh:
        return _colored(
            trimesh.creation.icosphere(subdivisions=3, radius=self.radius), self.color
        )


class FrameMarker(_PoseMarker):
    """
    A coordinate frame in each environment: red, green and blue axes for x, y and z.

    Args:
        env: The environment
        axis_length: The length of each axis
        axis_radius: The radius of each axis
        origin_size: The radius of the ball at the origin
        color: One RGBA color for the whole frame, or None for the standard axis colors
        debug: Decides when the marker is drawn, and in which environments

    Example::

        frame = FrameMarker(env, axis_length=0.2)
        frame.update(robot.get_pos(), robot.get_quat())
    """

    def __init__(
        self,
        env: GenesisEnv,
        axis_length: float = 0.2,
        axis_radius: float = 0.01,
        origin_size: float = 0.015,
        color: Color | None = None,
        debug: DebugVisualizer | None = None,
    ):
        super().__init__(env, debug)
        self.axis_length = axis_length
        self.axis_radius = axis_radius
        self.origin_size = origin_size
        self.color = color

    def _mesh(self) -> trimesh.Trimesh:
        axis_colors = [(1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0), (0.0, 0.0, 1.0, 1.0)]
        # The rotations that turn the +Z axis onto x, y and z
        rotate = trimesh.transformations.rotation_matrix
        to_axis = [
            rotate(math.pi / 2, (0.0, 1.0, 0.0)),
            rotate(-math.pi / 2, (1.0, 0.0, 0.0)),
            rotate(0.0, (0.0, 0.0, 1.0)),
        ]
        parts = []
        for color, rotation in zip(axis_colors, to_axis, strict=True):
            axis = trimesh.creation.cylinder(
                radius=self.axis_radius, height=self.axis_length, sections=SECTIONS
            )
            axis.apply_translation((0.0, 0.0, self.axis_length / 2))
            axis.apply_transform(rotation)
            parts.append(_colored(axis, self.color or color))
        origin = trimesh.creation.icosphere(subdivisions=2, radius=self.origin_size)
        parts.append(_colored(origin, self.color or (1.0, 1.0, 1.0, 1.0)))
        return trimesh.util.concatenate(parts)


class MeshMarker(_PoseMarker):
    """
    A copy of a mesh in each environment, for any shape you can build with trimesh.

    Args:
        env: The environment
        mesh: The mesh, built around its own origin. Color it with its vertex colors.
        debug: Decides when the marker is drawn, and in which environments

    Example::

        mesh = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
        box = MeshMarker(env, mesh)
        box.update(pos, quat)
    """

    def __init__(
        self,
        env: GenesisEnv,
        mesh: trimesh.Trimesh,
        debug: DebugVisualizer | None = None,
    ):
        super().__init__(env, debug)
        self.mesh = mesh

    def _mesh(self) -> trimesh.Trimesh:
        return self.mesh


def _colored(mesh: trimesh.Trimesh, color: Color) -> trimesh.Trimesh:
    """Color every vertex of `mesh` with one RGBA color, and return it"""
    mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=color)
    return mesh
