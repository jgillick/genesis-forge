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


class MeshBatch:
    """
    A mesh in each rendered environment. Genesis draws it once, then moves it with each update.

    Args:
        env: The environment
        mesh: The mesh, built around its own origin
        rendered_envs_idx: The environments the scene renders, one pose each
    """

    def __init__(
        self, env: GenesisEnv, mesh: trimesh.Trimesh, rendered_envs_idx: torch.Tensor
    ):
        self.env = env
        self.mesh = mesh
        self.rendered_envs_idx = rendered_envs_idx
        self._debug_object: Any = None
        """The debug object Genesis drew the mesh as, None until it's drawn"""
        self._shown = False
        """Whether the mesh has been posed since it was last hidden"""

    def set(self, poses: torch.Tensor, show: torch.Tensor):
        """
        Pose the mesh in each rendered environment, and hide it where `show` is False.

        Args:
            poses: The pose in each rendered environment, in the same coordinates as
                   `entity.get_pos()`, as a 4x4 transform matrix: the rotation (and any
                   scale) in the top-left 3x3, and the position in the last column. Shape
                   is (len(rendered_envs_idx), 4, 4).
            show: Which rendered environments show the mesh, shape (len(rendered_envs_idx),)
        """
        # A mesh scaled to nothing isn't drawn
        poses = poses.clone()
        poses[:, :3, :3] = torch.where(show[:, None, None], poses[:, :3, :3], 0.0)

        # Draw the mesh the first time, then move what Genesis drew after that
        scene = self.env.scene
        if self._debug_object is None:
            self._debug_object = scene.draw_debug_mesh(self.mesh, T=poses)
        else:
            scene.update_debug_objects((self._debug_object,), (poses,))
        self._shown = True

    def hide(self):
        """Hide the mesh in every environment."""
        if not self._shown:
            return
        # A pose that scales the mesh to nothing
        poses = torch.zeros(
            len(self.rendered_envs_idx), 4, 4, dtype=gs.tc_float, device=gs.device
        )
        poses[:, 3, 3] = 1.0
        self.env.scene.update_debug_objects((self._debug_object,), (poses,))
        self._shown = False


def mesh_batch(
    env: GenesisEnv, mesh: trimesh.Trimesh, rendered_envs_idx: torch.Tensor
) -> MeshBatch | legacy.LegacyMeshBatch:
    """A mesh in each rendered environment, drawn the way this version of Genesis supports."""
    if legacy.GENESIS_BEFORE_1_5:
        return legacy.LegacyMeshBatch(env, mesh, rendered_envs_idx)
    return MeshBatch(env, mesh, rendered_envs_idx)
