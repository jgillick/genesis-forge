from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, TypeVar

import genesis as gs
import torch
import trimesh

from genesis_forge.utils import debug_envs_idx, scene_rendered_envs_idx

from .markers import (
    AXIS_COLORS,
    ArcMarker,
    ArrowMarker,
    Color,
    FrameMarker,
    Marker,
    MeshMarker,
    SphereMarker,
)

if TYPE_CHECKING:
    from genesis_forge.genesis_env import GenesisEnv

MarkerT = TypeVar("MarkerT", bound=Marker)


class DebugVisualizer:
    """
    Draws arrows, spheres and other markers on your robots, to show what your environment
    is doing.

    The markers are drawn in every environment the scene renders (``rendered_envs_idx`` in
    the scene's ``VisOptions``).

    Args:
        env: The environment
        enabled: Whether to draw the markers
        envs_idx: Deprecated, and will be removed in a future version. The environments to
                  draw in, which must be rendered.
        fps: Deprecated, and will be removed in a future version. How many times per second
             of simulation the markers are drawn, instead of on every step.

    Example::

        class MyEnv(ManagedEnvironment):
            def config(self):
                ...
                # A goal 2 meters ahead of where each robot starts
                self.goal_pos = torch.zeros((self.num_envs, 3), device=gs.device)
                self.goal_pos[:, 0] = 2.0

                self.debug = DebugVisualizer(self)
                self.goal_marker = self.debug.sphere(radius=0.05, color=(1.0, 0.0, 0.0, 1.0))

            def step(self, actions):
                result = super().step(actions)
                self.goal_marker.update(self.goal_pos)  # <~ shape (num_envs, 3)
                return result
    """

    def __init__(
        self,
        env: GenesisEnv,
        enabled: bool = True,
        envs_idx: Sequence[int] | None = None,
        fps: float | None = None,
    ):
        # Deprecation warning for envs_idx and fps
        for name, value in (("envs_idx", envs_idx), ("fps", fps)):
            if value is not None:
                warnings.warn(
                    f"The debug visualizer's '{name}' setting is deprecated, and will be "
                    "removed in a future version.",
                    DeprecationWarning,
                    stacklevel=3,
                )
        self.env = env
        self.envs_idx = envs_idx
        self.fps = fps
        # The deprecated fps, as a number of steps between draws
        self._steps_per_draw = (
            max(1, math.ceil(1.0 / fps / env.dt)) if fps is not None else 1
        )
        self._enabled = enabled
        self._markers: list[Marker] = []
        self._envs_mask: torch.Tensor | None = None
        self._rendered_envs_idx: torch.Tensor | None = None

    @property
    def enabled(self) -> bool:
        """Whether to draw the markers. Turning it off hides every marker."""
        return self._enabled

    @enabled.setter
    def enabled(self, enabled: bool):
        if self._enabled and not enabled:
            self.hide()
        self._enabled = enabled

    @property
    def envs_mask(self) -> torch.Tensor:
        """Which environments the markers are drawn in, shape (num_envs,)"""
        if self._envs_mask is None:
            envs_idx = debug_envs_idx(self.env.scene, self.env.num_envs, self.envs_idx)
            self._envs_mask = torch.zeros(
                self.env.num_envs, dtype=torch.bool, device=gs.device
            )
            self._envs_mask[envs_idx] = True
        return self._envs_mask

    @property
    def rendered_envs_idx(self) -> torch.Tensor:
        """The environments the scene renders, shape (num rendered envs,)"""
        if self._rendered_envs_idx is None:
            rendered = scene_rendered_envs_idx(self.env.scene, self.env.num_envs)
            self._rendered_envs_idx = torch.tensor(
                rendered, dtype=torch.long, device=gs.device
            )
        return self._rendered_envs_idx

    def envs_to_draw(
        self, visible: torch.Tensor | None = None, force: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """
        The rendered environments, and which of them show a marker, or None when nothing
        is drawn on this step.

        Args:
            visible: Which environments show the marker, shape (num_envs,), or None for all
            force: Draw now, even if this step doesn't match the deprecated `fps`

        Returns:
            The rendered environments' indices, shape (num rendered envs,), and whether
            each of them shows the marker, shape (num rendered envs,)
        """
        if not self.should_draw(force):
            return None
        if not self.env.scene.is_built:
            return None

        show = self.envs_mask.clone()
        if visible is not None:
            show &= visible.to(gs.device, torch.bool)
        return self.rendered_envs_idx, show[self.rendered_envs_idx]

    def should_draw(self, force: bool = False) -> bool:
        """
        Whether the markers draw on this step, which is whenever the visualizer is on.

        Args:
            force: Draw now, even if this step doesn't match the deprecated `fps`, such as
                   right after a reset
        """
        if not self._enabled:
            return False
        if force:
            return True
        return self.env.step_count % self._steps_per_draw == 0

    def hide(self):
        """Hide every marker."""
        for marker in self._markers:
            marker.hide()

    def arrow(
        self, radius: float = 0.01, color: Color = (1.0, 0.0, 0.0, 1.0)
    ) -> ArrowMarker:
        """
        Create an arrow marker. See :class:`ArrowMarker`.

        Args:
            radius: The radius of the shaft
            color: The RGBA color
        """
        return self._add(ArrowMarker(self.env, radius=radius, color=color, debug=self))

    def arc(
        self,
        radius: float,
        max_sweep: float,
        width: float = 0.03,
        thickness: float = 0.0025,
        color: Color = (1.0, 0.0, 0.0, 1.0),
        steps: int = 8,
        min_sweep: float = 0.05,
    ) -> ArcMarker:
        """
        Create a flat arc marker, with an arrowhead at its end. See :class:`ArcMarker`.

        Args:
            radius: The radius of the arc, measured to the center of the band
            max_sweep: The longest sweep, in radians
            width: The radial width of the band
            thickness: The vertical thickness of the band
            color: The RGBA color
            steps: The number of arc lengths in each direction
            min_sweep: Sweeps shorter than this, in radians, are hidden
        """
        return self._add(
            ArcMarker(
                self.env,
                radius=radius,
                max_sweep=max_sweep,
                width=width,
                thickness=thickness,
                color=color,
                steps=steps,
                min_sweep=min_sweep,
                debug=self,
            )
        )

    def sphere(
        self, radius: float = 0.05, color: Color = (1.0, 0.0, 0.0, 1.0)
    ) -> SphereMarker:
        """
        Create a sphere marker. See :class:`SphereMarker`.

        Args:
            radius: The radius of the sphere
            color: The RGBA color
        """
        return self._add(SphereMarker(self.env, radius=radius, color=color, debug=self))

    def frame(
        self,
        axis_length: float = 0.2,
        axis_radius: float = 0.01,
        origin_size: float = 0.015,
        axis_colors: tuple[Color, Color, Color] = AXIS_COLORS,
        origin_color: Color = (1.0, 1.0, 1.0, 1.0),
    ) -> FrameMarker:
        """
        Create a coordinate frame marker. See :class:`FrameMarker`.

        Args:
            axis_length: The length of each axis
            axis_radius: The radius of each axis
            origin_size: The radius of the ball at the origin
            axis_colors: The RGBA colors of the x, y and z axes
            origin_color: The RGBA color of the ball at the origin
        """
        return self._add(
            FrameMarker(
                self.env,
                axis_length=axis_length,
                axis_radius=axis_radius,
                origin_size=origin_size,
                axis_colors=axis_colors,
                origin_color=origin_color,
                debug=self,
            )
        )

    def mesh(self, mesh: trimesh.Trimesh) -> MeshMarker:
        """
        Create a marker from your own mesh. See :class:`MeshMarker`.

        Args:
            mesh: The mesh, built around its own origin
        """
        return self._add(MeshMarker(self.env, mesh, debug=self))

    def _add(self, marker: MarkerT) -> MarkerT:
        """Keep the marker, so it's hidden when the debug drawing is turned off"""
        self._markers.append(marker)
        return marker
