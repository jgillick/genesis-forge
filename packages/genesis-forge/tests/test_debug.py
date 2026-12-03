"""Behavior of the debug markers and DebugVisualizer, against fake scenes that keep the
debug meshes the way Genesis >= 1.5 and Genesis < 1.5 do."""

import math

import numpy as np
import pytest
import torch
import trimesh

from genesis_forge.debug import (
    ArcMarker,
    ArrowMarker,
    DebugVisualizer,
    FrameMarker,
    MeshMarker,
    PoseMarker,
    SphereMarker,
)


def test_nothing_is_drawn_before_the_scene_is_built(env, debug_scene):
    debug_scene.is_built = False
    arrow = ArrowMarker(env)
    arrow.update(torch.zeros(env.num_envs, 3), torch.ones(env.num_envs, 3))
    assert debug_scene.meshes == []


def test_an_arrow_is_drawn_once_and_then_moved(env, debug_scene):
    arrow = ArrowMarker(env, radius=0.02)
    pos = torch.arange(env.num_envs * 3, dtype=torch.float32).reshape(-1, 3)
    vec = torch.tensor(
        [[0.5, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0], [3.0, 4.0, 0.0]]
    )
    arrow.update(pos, vec)
    arrow.update(pos + 1.0, vec * 0.5)

    assert len(debug_scene.meshes) == 2  # the shaft and the head
    assert torch.allclose(arrow._shaft._debug_object.poses[:, :3, 3], pos + 1.0)
    assert torch.allclose(debug_scene.arrow_vec(arrow), vec * 0.5, atol=1e-6)


def test_the_arrowhead_keeps_its_size_and_only_shortens_on_a_short_arrow(
    env, debug_scene
):
    arrow = ArrowMarker(env, radius=0.01)
    vec = torch.zeros(env.num_envs, 3)
    vec[:, 0] = torch.tensor([1.0, 0.5, 0.06, 0.02])
    arrow.update(torch.zeros(env.num_envs, 3), vec)

    head_scale = torch.linalg.norm(arrow._head._debug_object.poses[:, :3, 2], dim=-1)
    # Full size until the head would be over half the arrow (0.04 of 0.08)
    assert head_scale.tolist() == pytest.approx([1.0, 1.0, 0.75, 0.25])
    assert torch.allclose(debug_scene.arrow_vec(arrow), vec, atol=1e-6)


def test_an_arrow_is_hidden_where_not_visible_or_zero_and_can_come_back(
    env, debug_scene
):
    arrow = ArrowMarker(env)
    pos = torch.zeros(env.num_envs, 3)
    vec = torch.tensor([[1.0, 0.0, 0.0]] * env.num_envs)
    vec[1] = 0.0
    arrow.update(pos, vec, visible=torch.tensor([True, True, False, True]))
    assert debug_scene.shown(arrow._shaft._debug_object) == [0, 3]
    assert debug_scene.shown(arrow._head._debug_object) == [0, 3]

    vec[1] = torch.tensor([0.0, 0.3, 0.0])
    arrow.update(pos, vec)
    assert debug_scene.shown(arrow._head._debug_object) == [0, 1, 2, 3]
    assert torch.allclose(debug_scene.arrow_vec(arrow)[1], vec[1], atol=1e-6)


def test_a_marker_is_only_kept_for_the_rendered_envs(env, debug_scene):
    env.scene = type(debug_scene)(env.num_envs, rendered_envs_idx=[1, 3])
    sphere = SphereMarker(env)
    pos = torch.arange(env.num_envs * 3, dtype=torch.float32).reshape(-1, 3)
    sphere.update(pos)
    (drawn,) = env.scene.meshes
    assert env.scene.shown(drawn) == [1, 3]
    assert torch.allclose(drawn.poses[[1, 3], :3, 3], pos[[1, 3]])


def test_a_sphere_is_hidden_by_scaling_it_to_nothing(env, debug_scene):
    sphere = SphereMarker(env)
    pos = torch.ones(env.num_envs, 3)
    sphere.update(pos, visible=torch.tensor([False, True, True, False]))
    (drawn,) = debug_scene.meshes
    assert debug_scene.shown(drawn) == [1, 2]
    sphere.update(pos)
    assert debug_scene.shown(drawn) == [0, 1, 2, 3]


def test_a_mesh_marker_turns_with_its_quaternion(env, debug_scene):
    mesh = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    marker = MeshMarker(env, mesh)
    quat = torch.zeros(env.num_envs, 4)
    quat[:, 0] = math.cos(math.pi / 4)
    quat[:, 3] = math.sin(math.pi / 4)  # 90 degrees about z
    marker.update(torch.zeros(env.num_envs, 3), quat)

    (drawn,) = debug_scene.meshes
    assert drawn.mesh is mesh
    x_axis = drawn.poses[0, :3, 0]
    assert torch.allclose(x_axis, torch.tensor([0.0, 1.0, 0.0]), atol=1e-6)


def test_a_frame_has_red_green_and_blue_axes_along_x_y_and_z(env, debug_scene):
    frame = FrameMarker(env, axis_length=0.5)
    frame.update(torch.zeros(env.num_envs, 3))
    mesh = debug_scene.meshes[0].mesh
    colors = mesh.visual.vertex_colors[:, :3]
    for axis, rgb in enumerate([(255, 0, 0), (0, 255, 0), (0, 0, 255)]):
        tip = mesh.vertices[(colors == rgb).all(axis=1)].max(axis=0)
        assert tip[axis] == pytest.approx(0.5)


def test_a_frame_can_have_its_own_axis_colors(env, debug_scene):
    gray = (0.5, 0.5, 0.5, 1.0)
    frame = FrameMarker(env, axis_colors=(gray, gray, gray), origin_color=gray)
    frame.update(torch.zeros(env.num_envs, 3))
    colors = debug_scene.meshes[0].mesh.visual.vertex_colors[:, :3]
    assert (colors == 128).all()


def test_a_pose_marker_subclass_draws_its_own_mesh(env, debug_scene):
    class BoxMarker(PoseMarker):
        def _mesh(self) -> trimesh.Trimesh:
            box = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
            return self.color_mesh(box, (1.0, 1.0, 0.0, 1.0))

    pos = torch.ones(env.num_envs, 3)
    BoxMarker(env).update(pos)
    (drawn,) = debug_scene.meshes
    assert debug_scene.shown(drawn) == [0, 1, 2, 3]
    assert torch.allclose(drawn.poses[:, :3, 3], pos)


def make_arc(env) -> ArcMarker:
    return ArcMarker(env, radius=0.3, max_sweep=1.0, steps=8, min_sweep=0.05)


def shown_arcs(scene, arc) -> dict[int, list[int]]:
    """The envs that show each of the arc's lengths, by its signed length number"""
    shown = {step: scene.shown(mesh._debug_object) for step, mesh in arc._arcs.items()}
    return {step: envs for step, envs in shown.items() if envs}


def test_each_env_shows_the_arc_length_closest_to_its_sweep(env, debug_scene):
    arc = make_arc(env)
    arc.update(torch.zeros(env.num_envs, 3), torch.tensor([1.0, 0.25, -2.0, 0.01]))
    # A sweep past the longest is drawn at the longest, and one too small isn't drawn
    assert shown_arcs(debug_scene, arc) == {8: [0], 2: [1], -8: [2]}


def test_only_the_arc_lengths_in_use_are_built_and_moved(env, debug_scene):
    arc = make_arc(env)
    pos = torch.zeros(env.num_envs, 3)
    arc.update(pos, torch.full((env.num_envs,), 0.5))
    assert list(arc._arcs) == [4]

    arc.update(pos, torch.full((env.num_envs,), -0.5))
    assert shown_arcs(debug_scene, arc) == {
        -4: [0, 1, 2, 3]
    }  # the old length is hidden
    arc._arcs[4]._debug_object.poses[:, 0, 3] = 99.0  # moved only if it's touched again
    arc.update(pos, torch.full((env.num_envs,), -0.5))
    assert (arc._arcs[4]._debug_object.poses[:, 0, 3] == 99.0).all()


def test_arcs_sweep_their_own_direction(env, debug_scene):
    arc = make_arc(env)
    arc.update(torch.zeros(env.num_envs, 3), torch.tensor([1.0, -1.0, 0.0, 0.0]))

    def vertex_angles(step):
        """The angles of the arc mesh's vertices around its center"""
        vertices = arc._arcs[step].mesh.vertices
        return np.arctan2(vertices[:, 1], vertices[:, 0])

    ccw, cw = vertex_angles(8), vertex_angles(-8)
    assert ccw.min() > -0.01 and ccw.max() > 1.0
    assert cw.max() < 0.01 and cw.min() < -1.0


def test_an_arc_starts_at_its_start_angle(env, debug_scene):
    arc = make_arc(env)
    start = torch.full((env.num_envs,), math.pi / 2)
    arc.update(torch.zeros(env.num_envs, 3), torch.ones(env.num_envs), start)
    x_axis = arc._arcs[8]._debug_object.poses[0, :3, 0]
    assert torch.allclose(x_axis, torch.tensor([0.0, 1.0, 0.0]), atol=1e-6)


def test_hiding_a_hidden_marker_sends_nothing_to_genesis(env, debug_scene, monkeypatch):
    sphere = SphereMarker(env)
    sphere.update(torch.zeros(env.num_envs, 3))
    sphere.hide()
    updates = []
    monkeypatch.setattr(
        debug_scene, "update_debug_objects", lambda objs, poses: updates.append(objs)
    )
    sphere.hide()
    assert updates == []


def test_debug_visualizer_draws_on_every_step_while_on(env, debug_scene):
    debug = DebugVisualizer(env)
    for step in range(3):
        env.step_count = step
        assert debug.should_draw()
    debug.enabled = False
    assert not debug.should_draw()


def test_the_deprecated_fps_draws_on_some_steps_unless_forced(env, debug_scene):
    with pytest.warns(DeprecationWarning, match="fps"):
        debug = DebugVisualizer(env, fps=10)  # every 5 steps at dt=0.02
    draws = []
    for step in range(10):
        env.step_count = step
        draws.append(debug.should_draw())
    assert draws == [True, False, False, False, False] * 2
    env.step_count = 3
    assert debug.should_draw(force=True)


def test_the_deprecated_envs_idx_only_shows_markers_in_those_envs(env, debug_scene):
    with pytest.warns(DeprecationWarning, match="envs_idx"):
        debug = DebugVisualizer(env, envs_idx=[0, 2])
    debug.sphere().update(torch.zeros(env.num_envs, 3))
    (drawn,) = debug_scene.meshes
    assert debug_scene.shown(drawn) == [0, 2]


def test_turning_the_debug_visualizer_off_hides_its_markers_and_stops_drawing(
    env, debug_scene
):
    debug = DebugVisualizer(env)
    sphere = debug.sphere()
    pos = torch.zeros(env.num_envs, 3)
    sphere.update(pos)
    (drawn,) = debug_scene.meshes

    debug.enabled = False
    assert debug_scene.shown(drawn) == []
    sphere.update(pos)
    assert debug_scene.shown(drawn) == []

    debug.enabled = True
    sphere.update(pos)
    assert debug_scene.shown(drawn) == [0, 1, 2, 3]


def test_a_disabled_debug_visualizer_never_creates_its_markers(env, debug_scene):
    debug = DebugVisualizer(env, enabled=False)
    debug.sphere().update(torch.zeros(env.num_envs, 3))
    debug.enabled = False
    assert debug_scene.meshes == []


@pytest.mark.parametrize("envs_idx", [[5], [0, 4]])
def test_the_deprecated_envs_idx_must_be_rendered(env, debug_scene, envs_idx):
    with pytest.warns(DeprecationWarning):
        debug = DebugVisualizer(env, envs_idx=envs_idx)
    with pytest.raises(ValueError, match="not rendered"):
        debug.sphere().update(torch.zeros(env.num_envs, 3))


"""
Genesis < 1.5
"""


def test_legacy_genesis_redraws_each_shown_env_in_world_coordinates(
    env, legacy_debug_scene
):
    sphere = SphereMarker(env)
    pos = torch.ones(env.num_envs, 3)
    sphere.update(pos, visible=torch.tensor([True, False, True, False]))
    poses = list(legacy_debug_scene.nodes.values())
    # Each environment's offset is added: env 2 is 20 meters along x
    assert [pose[0, 3] for pose in poses] == pytest.approx([1.0, 21.0])

    sphere.update(pos, visible=torch.tensor([False, True, False, False]))
    poses = list(legacy_debug_scene.nodes.values())
    assert [pose[0, 3] for pose in poses] == pytest.approx([11.0])


def test_legacy_genesis_hides_by_removing_what_was_drawn(env, legacy_debug_scene):
    debug = DebugVisualizer(env)
    arrow = debug.arrow()
    arrow.update(torch.zeros(env.num_envs, 3), torch.ones(env.num_envs, 3))
    assert len(legacy_debug_scene.nodes) == env.num_envs * 2  # a shaft and a head each
    debug.enabled = False
    assert legacy_debug_scene.nodes == {}
