"""
Tests for the MJCF site reader in `genesis_forge.mjcf`.

These compile a model without building a Genesis scene, so they need no GPU and no
attached display. Two models that ship with Genesis already have sites, which is where the
expected values below come from.
"""

from types import SimpleNamespace
from typing import Any

import genesis as gs
import numpy as np
import pytest
from genesis.utils.geom import euler_to_quat, xyz_to_quat

from genesis_forge.mjcf import mjcf_sites

UR5E = "xml/universal_robots_ur5e/ur5e.xml"
PANDA = "xml/franka_emika_panda/panda_nohand.xml"
GO2_URDF = "urdf/go2/urdf/go2.urdf"

# An inline model, which `build_model` accepts in place of a path. The mount site is
# declared through a `<default>` class, in euler degrees, so what comes back proves
# MuJoCo resolved both before Genesis -- and us -- ever saw it.
MJCF_PROBE = """
<mujoco model="probe">
  <default>
    <default class="mount">
      <site pos="0 0 0.05" euler="0 30 0"/>
    </default>
  </default>
  <worldbody>
    <body name="torso">
      <geom type="box" size="0.1 0.1 0.1"/>
      <joint name="hinge" type="hinge" axis="0 0 1"/>
      <site name="imu" class="mount"/>
      <site size="0.01"/>
      <body name="foot" pos="0 0 -0.2">
        <geom type="sphere" size="0.03"/>
        <site name="foot_contact" size="0.02"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

# The two bodies a site cannot be mounted on by name: the worldbody, which only a
# fixed-base model keeps a link for, and a body the model leaves unnamed.
MJCF_AWKWARD_BODIES = """
<mujoco model="awkward">
  <worldbody>
    <site name="target" pos="0 0 2"/>
    <body name="trunk">
      <geom type="box" size="0.1 0.1 0.1"/>
      <body pos="0.3 0 0">
        <geom type="sphere" size="0.02"/>
        <site name="on_an_unnamed_body" pos="0.1 0 0"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def mjcf_entity(
    file: str,
    scale: float = 1.0,
    links: list[str] | None = None,
    aligned: bool = False,
    articulated: bool = True,
) -> Any:
    """
    Stands in for a RigidEntity loaded from an MJCF, which needs a built scene -- and so a
    GPU, or at least an attached display on macOS.

    The links form a chain, the way an arm's do: link 0 is the root, and every link after
    it is a child of the one before. `aligned` makes the root a free body that Genesis
    re-anchors when the scene is built, and `articulated` says whether the rest of the
    chain has joints, which is what decides whether Genesis goes through with it.
    """
    # The UR5E's real links, in its real order, so `wrist_3_link` sits at index 7 the way
    # it does on a built entity: resolution is by name, and an assertion against index 0
    # would pass just as well if it were by MuJoCo body index. The last three stand in for
    # the other two models the tests read.
    links = (
        links
        if links is not None
        else [
            "world",
            "base",
            "shoulder_link",
            "upper_arm_link",
            "forearm_link",
            "wrist_1_link",
            "wrist_2_link",
            "wrist_3_link",
            "ee_virtual_link",
            "attachment",
            "torso",
            "foot",
        ]
    )
    return SimpleNamespace(
        idx=3,
        # A real morph, since the format gate is an isinstance check -- built with
        # `model_construct` so its validators, which need `gs.init()`, stay out of it.
        morph=gs.morphs.MJCF.model_construct(
            file=file, visualization=True, scale=scale
        ),
        links=[
            SimpleNamespace(
                name=name,
                idx=i,
                idx_local=i,
                parent_idx=i - 1,
                # A root Genesis aligns is a free body, so it carries a free joint's
                # six dofs; those are not what makes the chain below it articulated.
                n_dofs=6 if i == 0 and aligned else (1 if articulated and i > 0 else 0),
                aligned=aligned and i == 0,
            )
            for i, name in enumerate(links)
        ],
    )


def test_mjcf_sites_reads_a_sites_link_and_pose():
    """
    The non-trivial rotation is the point of this case: a site whose quaternion is
    identity passes whatever convention `as_sensor_kwargs` uses.
    """
    sites = mjcf_sites(mjcf_entity(UR5E))

    assert list(sites) == ["attachment_site"]
    site = sites["attachment_site"]
    assert site.name == "attachment_site"
    assert site.link_name == "wrist_3_link"
    assert site.pos == pytest.approx((0.0, 0.1, 0.0))
    assert site.quat == pytest.approx((-0.5, 0.5, 0.5, 0.5))


def test_mjcf_sites_reads_a_site_with_no_offset():
    sites = mjcf_sites(mjcf_entity(PANDA))

    assert list(sites) == ["attachment_site"]
    site = sites["attachment_site"]
    assert site.link_name == "attachment"
    assert site.pos == pytest.approx((0.0, 0.0, 0.0))
    assert site.quat == pytest.approx((1.0, 0.0, 0.0, 0.0))


def test_mjcf_sites_resolves_default_classes_and_euler_angles():
    """
    MuJoCo compiles the model before Genesis translates it, so the `<default>` class and
    the euler angles are already resolved -- nothing here parses XML attributes.
    """
    sites = mjcf_sites(mjcf_entity(MJCF_PROBE))

    imu = sites["imu"]
    assert imu.link_name == "torso"
    assert imu.pos == pytest.approx((0.0, 0.0, 0.05))
    # 30 degrees about Y
    assert imu.quat == pytest.approx(
        xyz_to_quat(np.array([0.0, 30.0, 0.0]), degrees=True)
    )


def test_mjcf_sites_leaves_out_unnamed_sites():
    """The probe model has a third site with no name, which nothing could look up."""
    assert sorted(mjcf_sites(mjcf_entity(MJCF_PROBE))) == ["foot_contact", "imu"]


def test_mjcf_sites_is_empty_for_a_model_with_no_sites():
    assert mjcf_sites(mjcf_entity("xml/walker.xml")) == {}


def test_as_sensor_kwargs_inverts_the_conversion_genesis_applies():
    """
    Every Genesis sensor runs `euler_offset` through `euler_to_quat`, which is
    `xyz_to_quat(rpy=True, degrees=True)`. Getting the inverse wrong here does not raise --
    it silently mounts the sensor at the wrong angle -- so the round trip is pinned.
    """
    site = mjcf_sites(mjcf_entity(UR5E))["attachment_site"]

    euler = site.as_sensor_kwargs()["euler_offset"]

    assert euler == pytest.approx((0.0, -90.0, -90.0))
    # Back to the site's own quaternion, up to the sign that denotes the same rotation
    assert euler_to_quat([euler])[0] == pytest.approx(
        tuple(-v for v in site.quat), abs=1e-6
    )


def test_as_sensor_kwargs_is_a_genesis_sensor_placement():
    """These four are exactly what `KinematicSensorOptionsMixin` takes."""
    entity = mjcf_entity(UR5E)
    site = mjcf_sites(entity)["attachment_site"]

    kwargs = site.as_sensor_kwargs()

    assert set(kwargs) == {"entity_idx", "link_idx_local", "pos_offset", "euler_offset"}
    assert kwargs["entity_idx"] == 3
    assert kwargs["link_idx_local"] == 7  # wrist_3_link, found by name not by index
    assert kwargs["pos_offset"] == pytest.approx((0.0, 0.1, 0.0))
    assert all(type(angle) is float for angle in kwargs["euler_offset"])


def test_as_sensor_kwargs_refuses_a_link_genesis_reframes_when_the_scene_is_built():
    """
    Genesis re-anchors an aligned free body at the center of mass and principal axes of
    its fixed subtree at build time, re-expressing its geoms so the world geometry holds
    still. A site has no geom to re-express, so the offset would be left describing a frame
    that is gone -- a sensor quietly mounted somewhere the MJCF never put it.
    """
    entity = mjcf_entity(UR5E, aligned=True, articulated=False)
    site = mjcf_sites(entity)["attachment_site"]

    with pytest.raises(ValueError, match="align=False"):
        site.as_sensor_kwargs()


def test_as_sensor_kwargs_allows_an_aligned_root_that_drives_an_articulated_chain():
    """
    `RigidLink.aligned` is not enough on its own: Genesis skips the re-anchoring for a root
    with a DOF-bearing descendant, so every legged robot and arm keeps its frames. Refusing
    on the flag alone would break exactly the robots this is for.
    """
    entity = mjcf_entity(UR5E, aligned=True, articulated=True)
    site = mjcf_sites(entity)["attachment_site"]

    assert site.as_sensor_kwargs()["pos_offset"] == pytest.approx((0.0, 0.1, 0.0))


def test_mjcf_sites_scales_an_offset_with_the_morph():
    """Genesis scales the link positions by the morph's scale; the offset goes with them."""
    site = mjcf_sites(mjcf_entity(UR5E, scale=2.0))["attachment_site"]

    assert site.pos == pytest.approx((0.0, 0.2, 0.0))


def test_as_sensor_kwargs_for_a_link_the_entity_does_not_have_raises():
    entity = mjcf_entity(UR5E, links=["base", "shoulder_link"])
    site = mjcf_sites(entity)["attachment_site"]

    with pytest.raises(ValueError, match="wrist_3_link"):
        site.as_sensor_kwargs()


def test_a_site_on_an_unnamed_body_cannot_be_mounted():
    """
    Genesis names every unnamed body "", so two of them cannot be told apart. Saying so
    beats resolving the lookup to whichever body happened to be built last.
    """
    entity = mjcf_entity(MJCF_AWKWARD_BODIES, links=["trunk", ""])
    site = mjcf_sites(entity)["on_an_unnamed_body"]

    assert site.link_name is None
    with pytest.raises(ValueError, match="leaves unnamed"):
        site.as_sensor_kwargs()


def test_a_worldbody_site_mounts_on_a_fixed_base_model():
    """
    A fixed-base model keeps a 'world' link, and a camera or raycaster that watches the
    workspace from a fixed point is a real placement, so this is allowed.
    """
    entity = mjcf_entity(MJCF_AWKWARD_BODIES, links=["world", "trunk"])
    site = mjcf_sites(entity)["target"]

    assert site.link_name == "world"
    assert site.as_sensor_kwargs()["link_idx_local"] == 0


def test_a_worldbody_site_on_a_free_base_model_says_why_the_link_is_missing():
    """Genesis drops the 'world' link for anything but a fixed base."""
    entity = mjcf_entity(MJCF_AWKWARD_BODIES, links=["trunk"])
    site = mjcf_sites(entity)["target"]

    with pytest.raises(ValueError, match="worldbody"):
        site.as_sensor_kwargs()


def test_an_entity_that_is_not_an_mjcf_raises():
    """
    One character off in a config -- `mjcf_sites(self.ball)` -- used to come back as an
    AttributeError from deep inside, since a primitive morph has no file to read.
    """
    ball = SimpleNamespace(idx=0, morph=gs.morphs.Box.model_construct(), links=[])

    with pytest.raises(ValueError, match="Box morph, not an MJCF"):
        mjcf_sites(ball)


def test_an_entity_loaded_from_a_urdf_raises_rather_than_coming_back_empty():
    """
    A URDF's equivalent of a site is a massless fixed child link, which Genesis imports as
    a real link. Returning `{}` would read as "this robot has no sites" instead of "ask
    the entity directly", so the error has to name the way out.
    """
    robot = SimpleNamespace(
        idx=0, morph=gs.morphs.URDF.model_construct(file=GO2_URDF), links=[]
    )

    with pytest.raises(ValueError, match="links_to_keep"):
        mjcf_sites(robot)

    with pytest.raises(ValueError, match="get_link"):
        mjcf_sites(robot)
