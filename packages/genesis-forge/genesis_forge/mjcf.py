"""
The sites Genesis's MJCF importer throws away.

Genesis doesn't keep sites. Its importer works out where each `<site>` is on its parent body,
then drops it. Without this module, mounting a sensor on a site means copying the site's
numbers out of the XML by hand.

`mjcf_sites` recompiles the model with MuJoCo instead of parsing its XML, so its numbers are
the ones Genesis built the entity from: `<default>` classes applied, `childclass` resolved,
`euler="0 30 0"` already a quaternion.

Only MJCF models work. Anything else raises an error. See `mjcf_sites`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, TypedDict

import genesis as gs
import mujoco
import numpy as np
from genesis.utils.geom import quat_to_xyz

try:
    from genesis.utils.mjcf import build_model
except ImportError as error:  # pragma: no cover
    # A Genesis internal, so a future version is free to move it.
    raise ImportError(
        "genesis_forge.mjcf compiles MJCF models with an internal Genesis helper that "
        f"Genesis {gs.__version__} does not have: {error}. Upgrade genesis-forge, or open "
        "an issue if no release supports this version of Genesis yet."
    ) from error

if TYPE_CHECKING:
    from genesis.engine.entities import RigidEntity
    from genesis.engine.entities.rigid_entity.rigid_link import RigidLink


class SensorPlacement(TypedDict):
    """
    Where a sensor sits on an entity: what `Site.as_sensor_kwargs()` returns.

    They are the fields of `KinematicSensorOptionsMixin`, which every Genesis sensor takes
    its placement from.
    """

    entity_idx: int
    """The index of the entity the sensor is mounted on."""

    link_idx_local: int
    """The index of the link within that entity."""

    pos_offset: tuple[float, float, float]
    """The offset from the link's origin, in meters."""

    euler_offset: tuple[float, float, float]
    """The rotation from the link's frame, in degrees."""


@dataclass(frozen=True)
class Site:
    """
    A `<site>` declared in an MJCF model, as a sensor placement on a Genesis link.

    See `mjcf_sites`.
    """

    name: str
    """The site's name, as the MJCF declares it."""

    link_name: str | None
    """
    The name of the link (MuJoCo body) the site is attached to, or None if the model leaves
    that body unnamed.

    `'world'` means the site is declared in the model's `<worldbody>`, so it does not move
    with the robot. Genesis keeps a link by that name only for a fixed-base model.
    """

    pos: tuple[float, float, float]
    """
    The site's position in the link's frame, in meters, scaled by the morph's `scale`.
    """

    quat: tuple[float, float, float, float]
    """
    The site's orientation in the link's frame, as a (w, x, y, z) quaternion.

    Converting to euler angles calls Genesis's jitted geometry helpers, which need
    `gs.init()`, so `as_sensor_kwargs()` does it at the point the value reaches Genesis.
    """

    entity: RigidEntity = field(compare=False, repr=False)
    """The entity the site was read in."""

    def as_sensor_kwargs(self) -> SensorPlacement:
        """
        The placement keyword arguments for any Genesis sensor.

        Returns:
            `entity_idx`, `link_idx_local`, `pos_offset` and `euler_offset` (in degrees).

        Raises:
            ValueError: If the site's body is unnamed in the model, or if its link is one
                        Genesis reframes when the scene is built.

        Example::

            sites = mjcf_sites(self.robot)
            self.imu = self.scene.add_sensor(
                gs.sensors.IMU(**sites["imu"].as_sensor_kwargs(), delay=self.dt)
            )
        """
        if self.link_name is None:
            raise ValueError(
                f"Site '{self.name}' is on a body the model leaves unnamed. Genesis gives "
                "every unnamed body the same empty name, so there is no telling them "
                "apart -- name the body in the MJCF to mount a sensor on it."
            )
        link = next(
            (link for link in self.entity.links if link.name == self.link_name), None
        )
        if link is None:
            names = sorted(link.name for link in self.entity.links)
            message = (
                f"Site '{self.name}' is attached to '{self.link_name}', which is not a "
                f"link of the entity. Its links are: {names}."
            )
            # This is the usual result for a site declared in <worldbody>
            if self.link_name == "world":
                message += (
                    " The site is declared in the model's worldbody, and Genesis keeps a "
                    "'world' link only for a fixed-base model."
                )
            raise ValueError(message)
        aligned_root = self._aligned_root(link)
        if aligned_root is not None:
            raise ValueError(
                f"Site '{self.name}' is on '{self.link_name}', whose frame Genesis moves "
                f"when the scene is built, because '{aligned_root.name}' is a free body it "
                "aligns. Load the entity with gs.morphs.MJCF(..., align=False) to keep the "
                "frames the XML declares."
            )
        # Sensors apply euler_to_quat() to euler_offset, which is xyz_to_quat(rpy=True,
        # degrees=True), so only this flag pair inverts it. Anything else rotates the sensor.
        euler = quat_to_xyz(np.asarray(self.quat), rpy=True, degrees=True)
        return {
            "entity_idx": self.entity.idx,
            "link_idx_local": link.idx_local,
            "pos_offset": self.pos,
            "euler_offset": tuple(float(angle) for angle in euler),
        }

    def _aligned_root(self, link: RigidLink) -> RigidLink | None:
        """
        The free root whose reframing moves `link`'s frame at `scene.build()`, if any.

        Genesis re-anchors an aligned free root on its fixed subtree's center of mass,
        compensating in the geoms. A site has no geom, so its offset would be left
        describing the frame the body had before the build.

        Checking `aligned` isn't enough, because Genesis skips a root that drives a chain of
        joints. This repeats the test in `RigidEntity._align_free_roots`.
        """
        # Links come in build order, so one pass resolves every link's root.
        roots: dict[int, RigidLink] = {}
        for other in self.entity.links:
            roots[other.idx] = (
                other if other.parent_idx == -1 else roots[other.parent_idx]
            )

        root = roots[link.idx]
        if not root.aligned:
            return None
        # One joint anywhere under the root makes it an articulated chain, which Genesis
        # leaves where the XML put it. The root's own dofs don't count -- a free body has
        # six of them, and those are what make it a free root in the first place.
        for other in self.entity.links:
            if other is root or roots[other.idx] is not root:
                continue
            if other.n_dofs:
                return None
        return root


def mjcf_sites(entity: RigidEntity) -> dict[str, Site]:
    """
    Read the `<site>` elements of an MJCF model as sensor placement offsets.

    A site the model leaves unnamed is left out, since there is no name to look it up by. A
    site *on* an unnamed body is kept, but its `link_name` is None and it cannot be turned
    into a sensor placement -- Genesis gives every unnamed body the same empty name.

    Args:
        entity: The entity loaded from the MJCF.

    Returns:
        Each named site, keyed by its name.

    Raises:
        ValueError: If the entity was not loaded from an MJCF. A URDF has no sites, so it
                    raises rather than coming back empty, which would read as "this robot
                    has no sites".

    Example::

        sites = mjcf_sites(self.robot)
        self.imu = self.scene.add_sensor(
            gs.sensors.IMU(
                **sites["imu"].as_sensor_kwargs(),
                acc_noise=(0.01, 0.01, 0.01),
                delay=self.dt,
            )
        )
    """
    mj, scale = _compiled_mjcf(entity)
    sites: dict[str, Site] = {}
    for i in range(mj.nsite):
        name = mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_SITE, i)
        if not name:
            continue
        sites[name] = Site(
            name=name,
            link_name=mujoco.mj_id2name(
                mj, mujoco.mjtObj.mjOBJ_BODY, mj.site_bodyid[i]
            ),
            # Genesis scales an entity's link positions by the morph's scale, so the
            # offset to a point on a link has to be scaled with them.
            pos=tuple(float(v) * scale for v in mj.site_pos[i]),
            quat=tuple(float(v) for v in mj.site_quat[i]),
            entity=entity,
        )
    return sites


def _compiled_mjcf(entity: RigidEntity) -> tuple[mujoco.MjModel, float]:
    """
    Compile an entity's MJCF the way Genesis's importer does, and keep what it discards.

    Returns:
        The compiled `mujoco.MjModel`, and the scale its positions need.

    Raises:
        ValueError: If the entity was not loaded from an MJCF.
    """
    # A primitive morph has no file at all, so settle the format before reading anything
    # else off the morph.
    morph = entity.morph
    if isinstance(morph, gs.morphs.URDF | gs.morphs.Drone):
        raise ValueError(
            "This entity was loaded from a URDF, which declares no sites. Its equivalent "
            "of a site is a massless fixed child link, which Genesis imports as a real "
            'link -- so read it directly with robot.get_link("imu_link"), adding that '
            "link to the morph's links_to_keep if merge_fixed_links is on, which drops "
            "it otherwise."
        )
    if not isinstance(morph, gs.morphs.MJCF):
        raise ValueError(
            f"This entity was loaded from a {type(morph).__name__} morph, not an MJCF, "
            "so there is no MJCF to read sites out of."
        )
    # An MJCF morph never merges fixed links, so the compiled bodies match the entity's
    # links.
    return build_model(morph.file, not morph.visualization), morph.scale
