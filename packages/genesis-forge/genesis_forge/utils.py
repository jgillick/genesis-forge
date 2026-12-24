from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Literal, TypeVar

import genesis as gs
import torch

try:
    from genesis.engine.state_change import no_read_guard  # Genesis >= 1.5.1
except ImportError:
    try:
        from genesis.utils.misc import no_read_guard  # Genesis 1.5.0
    except ImportError:  # Genesis < 1.5 has no read guard
        no_read_guard = None

if TYPE_CHECKING:
    from genesis.engine.entities import RigidEntity
    from genesis.engine.entities.rigid_entity.rigid_link import RigidLink

    from genesis_forge.genesis_env import GenesisEnv

T = TypeVar("T")

VelocityFrame = Literal["base", "heading"]
"""
The frame an entity's velocity is expressed in.

- `"base"`: the base link's own frame, which tilts with the entity.
- `"heading"`: turns with the entity's heading but stays level with the ground, so
  pitching or rolling doesn't leak motion from one axis into another.
"""


def scene_rendered_envs_idx(scene: gs.Scene, num_envs: int) -> list[int]:
    """
    Get the indices of the environments the scene renders, as a list.

    Falls back to all environments when the scene's VisOptions do not restrict
    rendering.

    Args:
        scene: The Genesis scene
        num_envs: The total number of parallel environments

    Returns:
        The rendered environment indices
    """
    # Genesis < 1.4 exposed the VisOptions as `scene.vis_options`; 1.4 moved
    # them to `scene.options.vis`.
    vis_options = getattr(scene, "vis_options", None)
    if vis_options is None:
        vis_options = getattr(getattr(scene, "options", None), "vis", None)
    if vis_options is not None and vis_options.rendered_envs_idx is not None:
        return [int(i) for i in vis_options.rendered_envs_idx]
    return list(range(num_envs))


def debug_envs_idx(
    scene: gs.Scene, num_envs: int, envs_idx: Sequence[int] | None
) -> list[int]:
    """
    Get the environments a debug visualizer draws in, which must be ones the scene renders.

    Debug markers are only drawn in the environments the scene renders, so the visuals for
    an environment that isn't rendered would never show up.

    Args:
        scene: The Genesis scene
        num_envs: The total number of parallel environments
        envs_idx: The environments to draw in, or None for all the rendered environments

    Returns:
        The environment indices to draw in

    Raises:
        ValueError: If any of the environments are not rendered by the scene
    """
    rendered = scene_rendered_envs_idx(scene, num_envs)
    if envs_idx is None:
        return rendered
    envs_idx = [int(i) for i in envs_idx]
    not_rendered = sorted(set(envs_idx) - set(rendered))
    if not_rendered:
        raise ValueError(
            f"The debug visualizer's envs_idx includes environments that are not rendered: "
            f"{not_rendered}. Add them to rendered_envs_idx in the scene's VisOptions, "
            f"or remove them from envs_idx. The rendered environments are: {rendered}"
        )
    return envs_idx


def get_force(
    env: GenesisEnv, getter: Callable[..., torch.Tensor], *args, **kwargs
) -> torch.Tensor:
    """
    Return the force from `getter`, with zeros for the environments reset since the last step.

    A reset environment still holds the force from before its reset, so it's zeroed. Genesis
    >= 1.5 returns None for every environment after a reset, until the next step, so the
    force is read without that check.

    Only use this for forces, such as `entity.get_dofs_force`. A position or pose isn't zero
    after a reset, and reading it without the check can skip its update.

    Args:
        env: The environment
        getter: The force getter to call, which returns one row per environment
        *args, **kwargs: Passed to `getter`

    Example::

        force = get_force(env, robot.get_dofs_force, dofs_idx)
    """
    if no_read_guard is None:  # Genesis < 1.5
        force = getter(*args, **kwargs)
    else:
        with no_read_guard():
            force = getter(*args, **kwargs)
    reset = env.reset_envs_mask.view(-1, *([1] * (force.dim() - 1)))
    return force.masked_fill(reset, 0.0)


def entity_lin_vel(entity: RigidEntity, frame: VelocityFrame = "base") -> torch.Tensor:
    """
    Calculate an entity's linear velocity in its local frame.

    Args:
        entity: The entity to calculate the linear velocity of
        frame: The frame to express the velocity in. See `VelocityFrame`.

    Returns:
        torch.Tensor: Linear velocity in the local frame
    """
    if frame == "heading":
        return to_heading_frame(entity.get_vel(), entity.get_quat())
    if frame != "base":
        raise ValueError(f"Unknown velocity frame: {frame!r}")
    return to_base_frame(entity.get_vel(), entity.get_quat())


def entity_ang_vel(entity: RigidEntity, frame: VelocityFrame = "base") -> torch.Tensor:
    """
    Calculate an entity's angular velocity in its local frame.

    Args:
        entity: The entity to calculate the angular velocity of
        frame: The frame to express the velocity in. See `VelocityFrame`.

    Returns:
        torch.Tensor: Angular velocity in the local frame
    """
    if frame == "heading":
        return to_heading_frame(entity.get_ang(), entity.get_quat())
    if frame != "base":
        raise ValueError(f"Unknown velocity frame: {frame!r}")
    return to_base_frame(entity.get_ang(), entity.get_quat())


def entity_projected_gravity(entity: RigidEntity) -> torch.Tensor:
    """
    Calculate an entity's projected gravity in its local frame.

    Args:
        entity: The entity to calculate the projected gravity of

    Returns:
        torch.Tensor: Projected gravity in the local frame
    """
    quat = entity.get_quat()
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    # The negated third row of the rotation matrix, written out so there is no
    # gravity vector to allocate on the device every call.
    return torch.stack(
        (
            2.0 * (w * y - x * z),
            -2.0 * (y * z + w * x),
            2.0 * (x * x + y * y) - 1.0,
        ),
        dim=1,
    )


def heading_from_quat(quat: torch.Tensor) -> torch.Tensor:
    """
    The compass direction the entity's nose points, seen from above, in radians.

    This follows the nose, so tilting the entity moves it. It is not the yaw of an euler
    decomposition (`quat_to_xyz(quat)[:, 2]`), which tilting leaves where it was.

    Args:
        quat: Orientation quaternions in (w, x, y, z) order, shape (num_envs, 4)

    Returns:
        torch.Tensor: Heading in radians, shape (num_envs,)
    """
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    # The arctangent of the rotated +X axis: (1 - 2(y^2 + z^2), 2(xy + wz))
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def to_base_frame(vec: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
    """
    Rotate world-frame vectors into the base frame: the entity's own frame, which tilts
    with it.

    The quaternion has to be a unit quaternion, which is what the solver returns: the
    cross-product form below never divides by the norm.

    Args:
        vec: World-frame vectors, shape (num_envs, 3)
        quat: Unit orientation quaternions in (w, x, y, z) order, shape (num_envs, 4)

    Returns:
        torch.Tensor: The vectors in the base frame, shape (num_envs, 3)
    """
    # w keeps its trailing dim, as (num_envs, 1), so it broadcasts against the
    # (num_envs, 3) cross product below. Indexing it with 0 would give (num_envs,),
    # which broadcasts the wrong way round and silently returns garbage.
    w, axis = quat[:, :1], quat[:, 1:]
    # Rotating by the conjugate, so the axis is negated, which the -2.0 folds in
    t = -2.0 * torch.linalg.cross(axis, vec, dim=-1)
    return vec + w * t - torch.linalg.cross(axis, t, dim=-1)


def to_heading_frame(vec: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
    """
    Rotate world-frame vectors into the heading frame: the frame that turns with the
    entity's heading (see `heading_from_quat`) but stays level with the ground.

    Args:
        vec: World-frame vectors, shape (num_envs, 3)
        quat: Orientation quaternions in (w, x, y, z) order, shape (num_envs, 4)

    Returns:
        torch.Tensor: The vectors in the heading frame, shape (num_envs, 3)
    """
    heading = heading_from_quat(quat)
    cos_h, sin_h = torch.cos(heading), torch.sin(heading)
    x, y = vec[:, 0], vec[:, 1]
    return torch.stack((cos_h * x + sin_h * y, cos_h * y - sin_h * x, vec[:, 2]), dim=1)


def name_matches(name: str, pattern: str) -> bool:
    """
    Whether a name matches a pattern, either exactly or as a fully-anchored regex.

    Args:
        name: The name to test.
        pattern: The exact name, or regex, to test it against.

    Returns:
        True if the name matches.

    Raises:
        re.error: If the pattern is not valid regex.
    """
    return name == pattern or re.fullmatch(pattern, name) is not None


def assign_by_pattern(names: list[str], config: dict[str, T]) -> list[T | None]:
    """
    Resolve a `{<name pattern>: "value"}` config against an ordered list of names,
    and return a list with the values assigned to the index of the matching name.

    The first pattern to claim a name wins, so a config can list specific patterns
    before catch-alls and have them take precedence.

    Args:
        names: The names to assign values to, in the order values are returned.
        config: Maps a name pattern to the value to assign to the names it matches.

    Returns:
        One entry per name: the value assigned to it, or None if no pattern matched it.

    Raises:
        RuntimeError: If a pattern claimed no names -- either because it matched
                      nothing, or because an earlier pattern had already claimed
                      everything it matches. Both mean the entry does nothing, which
                      is nearly always a mistake in the configuration.

    Example::

        assign_by_pattern(
            ["hip", "knee_l", "knee_r"],
            {"knee_.*": 30.0, ".*": 50.0}
        )
        # -> [50.0, 30.0, 30.0]
    """
    assigned: list[T | None] = [None] * len(names)
    for pattern, value in config.items():
        found = False
        for i, name in enumerate(names):
            if assigned[i] is None and name_matches(name, pattern):
                assigned[i] = value
                found = True
        if not found:
            unassigned = [n for n, a in zip(names, assigned, strict=True) if a is None]
            raise RuntimeError(
                f"'{pattern}' not found among the unassigned names: {unassigned}"
            )
    return assigned


def inf_to_none(values: torch.Tensor | Sequence[float]) -> list[float | None]:
    """
    Convert values to a list of floats, with each infinite value replaced by None.

    JSON has no infinity, so a deployment bundle writes an unbounded value as null.

    Example::

        inf_to_none(torch.tensor([1.0, float("inf"), float("-inf")]))
        # -> [1.0, None, None]
    """
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().tolist()
    return [None if math.isinf(value) else float(value) for value in values]


def links_by_name_pattern(entity: RigidEntity, name_pattern: str) -> list[RigidLink]:
    """
    Find a list of entity links by name regex pattern.

    Args:
        entity: The entity to find the links in.
        name_pattern: The name regex patterns of the links to find.

    Returns:
        List of RigidLink objects.
    """
    return [link for link in entity.links if name_matches(link.name, name_pattern)]


def apply_external_wrench(
    entity: RigidEntity,
    links_idx_local: list[int],
    envs_idx: torch.Tensor,
    force: torch.Tensor | None = None,
    torque: torch.Tensor | None = None,
) -> None:
    """
    Apply a force and/or torque to an entity's links, for the next simulation step.

    The values are in the world frame, and the force is applied to each link's center of mass.
    Works with all the versions of Genesis that Genesis Forge supports.

    Args:
        entity: The entity to apply the force to.
        links_idx_local: The local indices of the links.
        envs_idx: The environment ids to apply the force in.
        force: The force for each link, in newtons. Shape is (len(envs_idx), len(links_idx_local), 3).
        torque: The torque for each link, in newton-meters. Same shape as the force.
    """
    if force is None and torque is None:
        raise ValueError("Either force or torque is required")

    solver = entity.solver
    links_idx = [entity.links[i].idx for i in links_idx_local]

    # Genesis >= 1.4
    if hasattr(solver, "apply_links_external_wrench"):
        solver.apply_links_external_wrench(
            force=force,
            torque=torque,
            links_idx=links_idx,
            envs_idx=envs_idx,
            ref=gs.link_ref_frame.link_COM,  # pyright: ignore[reportAttributeAccessIssue]
        )
        return

    # Genesis < 1.4
    if force is not None:
        solver.apply_links_external_force(
            force, links_idx=links_idx, envs_idx=envs_idx, ref="link_com"
        )
    if torque is not None:
        solver.apply_links_external_torque(
            torque, links_idx=links_idx, envs_idx=envs_idx
        )


def get_links_mass(
    entity: RigidEntity,
    links_idx_local: list[int] | None = None,
) -> torch.Tensor:
    """
    The mass of each of an entity's links, in kg.

    Works with all the versions of Genesis that Genesis Forge supports. The accessor
    was renamed from ``get_links_inertial_mass`` in Genesis 1.4.

    Args:
        entity: The entity to read from.
        links_idx_local: The local indices of the links. Defaults to every link.

    Returns:
        Shape ``(n_links,)``, or ``(n_envs, n_links)`` when the scene batches link info.
    """
    # Genesis >= 1.4
    if hasattr(entity, "get_links_mass"):
        mass = entity.get_links_mass(links_idx_local=links_idx_local)
    else:
        mass = entity.get_links_inertial_mass(
            links_idx_local=links_idx_local
        )  # pyright: ignore[reportAttributeAccessIssue]
    return torch.as_tensor(mass, device=gs.device, dtype=gs.tc_float)


def set_links_mass(
    entity: RigidEntity,
    mass: torch.Tensor,
    links_idx_local: list[int] | None = None,
    envs_idx: torch.Tensor | None = None,
) -> None:
    """
    Set the mass of an entity's links, in kg.

    Works with all the versions of Genesis that Genesis Forge supports. The setter was
    renamed from ``set_links_inertial_mass`` in Genesis 1.4.

    Args:
        entity: The entity to write to.
        mass: The mass of each link. Shape ``(n_links,)`` or ``(len(envs_idx), n_links)``;
              per-environment values need ``RigidOptions(batch_links_info=True)``.
        links_idx_local: The local indices of the links. Defaults to every link.
        envs_idx: The environments to write to. Defaults to all of them.
    """
    # Genesis >= 1.4
    if hasattr(entity, "set_links_mass"):
        entity.set_links_mass(mass, links_idx_local=links_idx_local, envs_idx=envs_idx)
        return
    entity.set_links_inertial_mass(  # pyright: ignore[reportAttributeAccessIssue]
        mass, links_idx_local=links_idx_local, envs_idx=envs_idx
    )


def get_links_com(
    entity: RigidEntity,
    links_idx_local: list[int] | None = None,
) -> torch.Tensor | None:
    """
    The center of mass of each of an entity's links, as an offset in its local frame.

    Returns None on a version of Genesis that has no accessor for it, and instead takes
    a *shift* from the model's center of mass (< 1.4). Pass whatever this returns
    straight to `set_links_com_offset`, which handles both.

    Args:
        entity: The entity to read from.
        links_idx_local: The local indices of the links. Defaults to every link.

    Returns:
        Shape ``(n_links, 3)``, or ``(n_envs, n_links, 3)`` when the scene batches link
        info, or None.
    """
    # Genesis >= 1.4
    if not hasattr(entity, "get_links_COM"):
        return None
    com = entity.get_links_COM(links_idx_local=links_idx_local)
    return torch.as_tensor(com, device=gs.device, dtype=gs.tc_float)


def set_links_com_offset(
    entity: RigidEntity,
    offset: torch.Tensor,
    model_com: torch.Tensor | None,
    links_idx_local: list[int] | None = None,
    envs_idx: torch.Tensor | None = None,
) -> None:
    """
    Move each link's center of mass this far from where the robot model puts it.

    Genesis 1.4 sets the center of mass outright, while earlier versions set a shift
    from the model's, so this takes the offset and the model's own value and writes
    whichever the installed version wants.

    Args:
        entity: The entity to write to.
        offset: How far to move each link's center of mass, in metres, along each axis.
                Shape ``(len(envs_idx), n_links, 3)``.
        model_com: The center of mass the robot model gives for those links, from
                     `get_links_com`. Ignored, and may be None, on a version that
                     takes a shift.
        links_idx_local: The local indices of the links. Defaults to every link.
        envs_idx: The environments to write to. Defaults to all of them.
    """
    # Genesis >= 1.4
    if hasattr(entity, "set_links_COM"):
        if model_com is None:
            raise ValueError(
                "model_com is required on this version of Genesis, which sets the "
                "center of mass outright rather than as a shift. Read it with "
                "get_links_com()."
            )
        entity.set_links_COM(
            model_com + offset,
            links_idx_local=links_idx_local,
            envs_idx=envs_idx,
        )
        return
    entity.set_COM_shift(  # pyright: ignore[reportAttributeAccessIssue]
        offset, links_idx_local=links_idx_local, envs_idx=envs_idx
    )
