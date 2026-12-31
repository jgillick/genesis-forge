"""
The preview worker's robots: building one, writing it as a GLB, posing it, and a sensor's rays.
"""

from __future__ import annotations

import math
import os
from typing import Any

import genesis as gs
import numpy as np
import torch
import trimesh
from genesis.ext import urdfpy
from genesis.utils.geom import quat_to_R, transform_pos_quat_by_trans_quat
from genesis.utils.misc import get_assets_dir

from genesis_forge.mjcf import mjcf_sites
from genesis_forge.spec.schema import RobotSpec

from .stages import report_stage

# How many decimals of a joint limit to keep. Genesis's float32 isn't precise beyond them.
LIMIT_DECIMALS = 6
# What Genesis gives as the parent of a link that has none
NO_PARENT = -1

# The robot the worker built last, by its preview key. Only one is kept: Genesis can't free a
# scene, and the builder shows one robot at a time.
_built: dict[str, Any] = {}
# The pose the file of that robot gives its base, by the same key
_file_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def robot_entity(key: str, robot: dict, cwd: str) -> Any:
    """
    The robot entity for ``key``. If it isn't the one built last, this builds a scene with only
    the robot in it, at the origin.
    """
    if key in _built:
        return _built[key]
    report_stage("building")
    spec = RobotSpec.from_dict(robot)
    os.chdir(cwd)
    scene = gs.Scene(show_viewer=False)
    morph_class = getattr(gs.morphs, spec.morph)
    entity = scene.add_entity(morph_class(file=spec.file, **spec.options))
    scene.build()
    _built.clear()
    _built[key] = entity
    _file_poses.clear()
    _file_poses[key] = _link_pose(entity.base_link)
    return entity


def one_dof_joints(robot: Any, positions: dict[str, float]) -> list[Any]:
    """The robot's joints that ``positions`` has a position for, leaving out a free base."""
    return [
        joint for joint in robot.joints if joint.n_dofs == 1 and joint.name in positions
    ]


def export_robot(key: str, robot: dict, cwd: str, out: str) -> dict:
    """
    Build the robot at the origin, write its GLB to ``out``, and describe its links, joints and
    sites.
    """
    entity = robot_entity(key, robot, cwd)
    report_stage("exporting")
    _write_glb(entity, out)
    return {
        "links": _links(entity),
        "merged_links": _merged_links(entity),
        "joints": [_joint(entity, joint) for joint in entity.joints],
        "sites": _sites(entity),
        "n_dofs": int(entity.n_dofs),
    }


def _link_pose(link: Any) -> tuple[np.ndarray, np.ndarray]:
    """A link's position and quaternion in the world."""
    pos = link.get_pos().cpu().numpy().reshape(-1)[:3]
    quat = link.get_quat().cpu().numpy().reshape(-1)[:4]
    return pos, quat


def _transform(pos: Any, quat: Any) -> np.ndarray:
    """A position and quaternion as a 4x4 matrix."""
    matrix = np.eye(4)
    matrix[:3, :3] = quat_to_R(np.asarray(quat, dtype=np.float64))
    matrix[:3, 3] = np.asarray(pos, dtype=np.float64)
    return matrix


def _write_glb(entity: Any, out: str) -> None:
    """
    Write the robot's visual meshes to a GLB file, with a node for each link. Every node is a
    direct child of the scene, at its link's world pose. The tree of links is in the metadata.
    """
    glb = trimesh.Scene()
    for link in entity.links:
        glb.graph.update(
            frame_from=glb.graph.base_frame,
            frame_to=link.name,
            matrix=_transform(*_link_pose(link)),
        )
        for index, vgeom in enumerate(link.vgeoms):
            mesh = vgeom.get_trimesh().copy()
            mesh.apply_transform(_transform(vgeom.init_pos, vgeom.init_quat))
            mesh_name = f"{link.name}/{index}"
            glb.add_geometry(
                mesh,
                geom_name=mesh_name,
                node_name=mesh_name,
                parent_node_name=link.name,
            )
    glb.export(out, file_type="glb")


def _links(entity: Any) -> list[dict]:
    """The robot's links, each with its parent's index in this list and its world pose."""
    # A link's parent_idx counts across the whole scene
    local_idx = {link.idx: link.idx_local for link in entity.links}
    links = []
    for link in entity.links:
        pos, quat = _link_pose(link)
        links.append(
            {
                "name": link.name,
                "index": link.idx_local,
                "parent": local_idx.get(link.parent_idx, NO_PARENT),
                "pos": pos.tolist(),
                "quat": quat.tolist(),
            }
        )
    return links


def _merged_links(entity: Any) -> list[str]:
    """
    The links of a URDF that Genesis merged into their parents. It merges links on fixed joints
    unless links_to_keep names them, so the builder offers these for links_to_keep.
    """
    morph = entity.morph
    if not isinstance(morph, gs.morphs.URDF) or not morph.merge_fixed_links:
        return []
    # Genesis has already read a xacro file into a URDF object
    urdf = morph.file
    if not isinstance(urdf, urdfpy.URDF):
        urdf = urdfpy.URDF.load(os.path.join(get_assets_dir(), urdf))
    built_names = {link.name for link in entity.links}
    return [link.name for link in urdf.links if link.name not in built_names]


def _joint(entity: Any, joint: Any) -> dict:
    """A joint's type, link, degrees of freedom, and the limits of each."""
    dofs_idx = [int(dof) for dof in joint.dofs_idx_local]
    limits = []
    # A fixed joint has no dofs, and so no limits
    if dofs_idx:
        lower, upper = entity.get_dofs_limit(dofs_idx)
        pairs = torch.stack([lower, upper], dim=-1).reshape(-1, 2).tolist()
        limits = [[_joint_limit(value) for value in pair] for pair in pairs]
    return {
        "name": joint.name,
        "type": getattr(joint.type, "name", str(joint.type)).lower(),
        "link": joint.link.name,
        "dofs": dofs_idx,
        "limits": limits,
    }


def _joint_limit(value: float) -> float | None:
    """A joint limit for JSON, which has no infinity, so a joint without a limit gets None."""
    is_finite = math.isfinite(value)
    return round(value, LIMIT_DECIMALS) if is_finite else None


def _sites(entity: Any) -> list[dict]:
    """
    An MJCF robot's sites, to mount sensors on: each one's link, and its pose on that link.
    "problem" says why a sensor can't go on a site, like one on a free body that Genesis moves.
    """
    if not isinstance(entity.morph, gs.morphs.MJCF):
        return []
    sites = []
    for site in mjcf_sites(entity).values():
        try:
            site.as_sensor_kwargs()
            problem = None
        except ValueError as error:
            problem = str(error)
        sites.append(
            {
                "name": site.name,
                "link": site.link_name,
                "pos": list(site.pos),
                "quat": list(site.quat),
                "problem": problem,
            }
        )
    return sites


def pose_robot(
    key: str,
    robot: dict,
    cwd: str,
    joints: dict[str, float],
    pos: list[float],
    quat: list[float],
) -> dict:
    """
    Place the robot where a scene with this ``pos`` and ``quat`` starts it, and set its one-dof
    joints, then report its links and lowest point.
    """
    entity = robot_entity(key, robot, cwd)
    # A scene adds the spec's pose to the one in the robot's file, and an MJCF often has its base
    # at standing height. set_pos replaces both, so without the file's pose, the robot would be
    # measured lower than it starts.
    base_pos, base_quat = transform_pos_quat_by_trans_quat(
        *_file_poses[key], np.asarray(pos), np.asarray(quat)
    )
    entity.set_pos(base_pos)
    entity.set_quat(base_quat)
    posed_joints = one_dof_joints(entity, joints)
    if posed_joints:
        entity.set_dofs_position(
            [float(joints[joint.name]) for joint in posed_joints],
            dofs_idx_local=[joint.dofs_idx_local[0] for joint in posed_joints],
            zero_velocity=True,
        )
    links_pos = entity.get_links_pos().cpu().numpy()
    links_quat = entity.get_links_quat().cpu().numpy()
    # The collision shapes, not the visual meshes, are what touch the ground
    lowest = float(entity.get_AABB()[0, 2]) if entity.n_geoms else None
    return {
        "links": [
            {
                "name": link.name,
                "pos": links_pos[link.idx_local].tolist(),
                "quat": links_quat[link.idx_local].tolist(),
            }
            for link in entity.links
        ],
        "lowest": lowest,
    }


def pattern_rays(pattern: dict) -> dict:
    """The rays of a raycaster pattern given as ``{"type": "GridPattern", ...}``."""
    options = dict(pattern)
    pattern_class = getattr(gs.sensors, options.pop("type"))
    rays = pattern_class(**options)
    return {
        "starts": rays.ray_starts.reshape(-1, 3).cpu().tolist(),
        "dirs": rays.ray_dirs.reshape(-1, 3).cpu().tolist(),
    }
