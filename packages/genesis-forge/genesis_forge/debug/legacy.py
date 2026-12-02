"""
Debug drawing for Genesis < 1.5, which draws each debug object once, in world coordinates.

Remove this module, and its use in `mesh_batch.mesh_batch`, once Genesis 1.5 is the minimum
version (it needs Python 3.12+).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import genesis as gs
import torch
import trimesh

if TYPE_CHECKING:
    from genesis_forge.genesis_env import GenesisEnv

GENESIS_BEFORE_1_5 = tuple(int(part) for part in gs.__version__.split(".")[:2]) < (1, 5)
"""Genesis 1.5 can place one debug object in each environment, and move it."""


class LegacyMeshBatch:
    """
    A mesh in each rendered environment, for Genesis < 1.5. It draws a copy of the mesh for
    each environment on every update, and removes the copies it drew before.

    Args:
        env: The environment
        mesh: The mesh, built around its own origin
        rows: The rendered environments, one pose each
    """

    def __init__(self, env: GenesisEnv, mesh: trimesh.Trimesh, rows: torch.Tensor):
        self.env = env
        self.mesh = mesh
        self.rows = rows
        self._nodes: list[Any] = []

    def set(self, T: torch.Tensor, show: torch.Tensor):
        """
        Pose the mesh in each rendered environment, and hide it where `show` is False.

        Args:
            T: The pose in each rendered environment, in its own coordinates. Scale is
               allowed. Shape is (len(rows), 4, 4).
            show: Which rendered environments show the mesh, shape (len(rows),)
        """
        self.hide()
        scene = self.env.scene
        # Each copy is drawn in world coordinates, so add the environment's offset
        offset = torch.as_tensor(scene.envs_offset, dtype=T.dtype, device=T.device)
        T = T.clone()
        T[:, :3, 3] += offset[self.rows]
        for pose in T[show].cpu().numpy():
            self._nodes.append(scene.draw_debug_mesh(self.mesh, T=pose))

    def hide(self):
        """Hide the mesh in every environment."""
        for node in self._nodes:
            self.env.scene.clear_debug_object(node)
        self._nodes = []
