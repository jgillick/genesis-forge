"""
One mesh, posed in each environment the scene renders. Every marker is drawn with these.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import genesis as gs
import torch
import trimesh

from . import legacy

if TYPE_CHECKING:
    from genesis_forge.genesis_env import GenesisEnv

HIDDEN_POS = (0.0, 0.0, -1000.0)
"""Where a hidden mesh is moved to, far below the ground"""


class MeshBatch:
    """
    A mesh in each rendered environment. Genesis draws it once, then moves it with each update.

    Args:
        env: The environment
        mesh: The mesh, built around its own origin
        rows: The rendered environments, one pose each
    """

    def __init__(self, env: GenesisEnv, mesh: trimesh.Trimesh, rows: torch.Tensor):
        self.env = env
        self.mesh = mesh
        self.rows = rows
        self._obj: Any = None

    def set(self, T: torch.Tensor, show: torch.Tensor):
        """
        Pose the mesh in each rendered environment, and hide it where `show` is False.

        Args:
            T: The pose in each rendered environment, in its own coordinates. Scale is
               allowed. Shape is (len(rows), 4, 4).
            show: Which rendered environments show the mesh, shape (len(rows),)
        """
        hidden_pos = torch.tensor(HIDDEN_POS, dtype=gs.tc_float, device=gs.device)
        T = T.clone()
        # A mesh scaled to nothing isn't drawn
        T[:, :3, :3] *= show[:, None, None]
        T[:, :3, 3] = torch.where(show[:, None], T[:, :3, 3], hidden_pos)

        scene = self.env.scene
        if self._obj is None:
            start = torch.eye(4, dtype=gs.tc_float, device=gs.device).repeat(
                len(T), 1, 1
            )
            start[:, :3, 3] = hidden_pos
            self._obj = scene.draw_debug_mesh(self.mesh, T=start)
        scene.update_debug_objects((self._obj,), (T,))

    def hide(self):
        """Hide the mesh in every environment."""
        if self._obj is not None:
            T = torch.eye(4, dtype=gs.tc_float, device=gs.device).repeat(
                len(self.rows), 1, 1
            )
            self.set(T, torch.zeros(len(self.rows), dtype=torch.bool, device=gs.device))


def mesh_batch(
    env: GenesisEnv, mesh: trimesh.Trimesh, rows: torch.Tensor
) -> MeshBatch | legacy.LegacyMeshBatch:
    """A mesh in each rendered environment, drawn the way this version of Genesis supports."""
    if legacy.GENESIS_BEFORE_1_5:
        return legacy.LegacyMeshBatch(env, mesh, rows)
    return MeshBatch(env, mesh, rows)
