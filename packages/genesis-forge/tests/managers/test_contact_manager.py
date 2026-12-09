"""Behavior of ContactManager: link resolution, the with-filter, air-time state
tracking, and the buffer lifecycle.

Uses a FakeEntity/FakeScene -- no Genesis scene is built. `_calculate_contact_forces`
needs a real rigid solver, so it is exercised by running an example instead.
`_calculate_air_time` only reads `.contacts`, so it is covered here directly.
"""

import pytest
import torch

from genesis_forge.managers import ContactManager


class FakeLink:
    def __init__(self, name, idx, idx_local):
        self.name = name
        self.idx = idx
        self.idx_local = idx_local


class FakeEntity:
    def __init__(self, links):
        self.links = links


class FakeVisOptions:
    def __init__(self, rendered_envs_idx=None):
        self.rendered_envs_idx = rendered_envs_idx


class FakeScene:
    def __init__(self, dt=0.02, vis_options=None):
        self.dt = dt
        self.vis_options = vis_options


def make_robot():
    return FakeEntity(
        [
            FakeLink("FL_foot", idx=100, idx_local=0),
            FakeLink("FR_foot", idx=101, idx_local=1),
            FakeLink("RL_foot", idx=102, idx_local=2),
            FakeLink("base", idx=103, idx_local=3),
        ]
    )


"""
build() -- link resolution
"""


def test_build_resolves_links_in_pattern_list_order_not_entity_order(env):
    env.robot = make_robot()
    env.scene = FakeScene()
    mgr = ContactManager(env, link_names=["RL_foot", "FL_foot"])
    mgr.build()

    # "RL_foot" is listed first, even though FL_foot comes first on the entity.
    assert mgr.link_ids.tolist() == [102, 100]
    assert mgr.local_link_ids.tolist() == [2, 0]


def test_build_resolves_a_single_regex_matching_several_links(env):
    env.robot = make_robot()
    env.scene = FakeScene()
    mgr = ContactManager(env, link_names=[".*_foot"])
    mgr.build()

    assert mgr.link_ids.tolist() == [100, 101, 102]


def test_build_raises_when_a_pattern_matches_no_links(env):
    env.robot = make_robot()
    env.scene = FakeScene()
    mgr = ContactManager(env, link_names=["nonexistent"])
    with pytest.raises(RuntimeError, match="not found"):
        mgr.build()


"""
build() -- the with-filter (contacts against a specific other entity/links)
"""


def test_build_with_entity_alone_selects_every_link_of_that_entity(env):
    env.robot = make_robot()
    env.terrain = FakeEntity([FakeLink("ground", idx=200, idx_local=0)])
    env.scene = FakeScene()
    mgr = ContactManager(env, link_names=[".*_foot"], with_entity=env.terrain)
    mgr.build()

    assert mgr._with_link_ids.tolist() == [200]


def test_build_with_links_names_filters_the_default_robot_entity(env):
    env.robot = make_robot()
    env.scene = FakeScene()
    mgr = ContactManager(env, link_names=[".*_foot"], with_links_names=["base"])
    mgr.build()

    assert mgr._with_link_ids.tolist() == [103]


def test_build_without_a_with_filter_leaves_with_link_ids_empty(env):
    env.robot = make_robot()
    env.scene = FakeScene()
    mgr = ContactManager(env, link_names=[".*_foot"])
    mgr.build()

    assert mgr._with_link_ids.numel() == 0


def test_build_with_a_list_of_entities_concatenates_their_links(env):
    """Obstacle avoidance: contacts are filtered against several obstacle entities at once."""
    env.robot = make_robot()
    env.scene = FakeScene()
    obstacles = [
        FakeEntity([FakeLink("box_1", idx=200, idx_local=0)]),
        FakeEntity([FakeLink("box_2", idx=201, idx_local=0)]),
        FakeEntity([FakeLink("box_3", idx=202, idx_local=0)]),
    ]
    mgr = ContactManager(env, link_names=[".*_foot"], with_entity=obstacles)
    mgr.build()

    assert mgr._with_link_ids.tolist() == [200, 201, 202]


def test_build_with_an_empty_entity_list_raises(env):
    """An empty filter would silently match nothing, rather than everything."""
    env.robot = make_robot()
    env.scene = FakeScene()
    with pytest.raises(ValueError, match="empty list"):
        ContactManager(env, link_names=[".*_foot"], with_entity=[])


def test_build_without_link_names_tracks_every_link_of_the_entity(env):
    env.robot = make_robot()
    env.scene = FakeScene()
    mgr = ContactManager(env, with_entity=[FakeEntity([FakeLink("box", 200, 0)])])
    mgr.build()

    assert mgr.link_ids.tolist() == [100, 101, 102, 103]


"""
build() -- buffers
"""


def test_build_allocates_contact_buffers_with_the_right_shape(env):
    env.robot = make_robot()
    env.scene = FakeScene()
    mgr = ContactManager(env, link_names=[".*_foot"])
    mgr.build()

    assert mgr.contacts.shape == (env.num_envs, 3, 3)
    assert mgr.contact_positions.shape == (env.num_envs, 3, 3)


def test_build_allocates_air_time_buffers_only_when_tracking(env):
    env.robot = make_robot()
    env.scene = FakeScene()
    mgr = ContactManager(env, link_names=[".*_foot"], track_air_time=True)
    mgr.build()

    assert mgr.last_air_time.shape == (env.num_envs, 3)
    assert mgr.current_air_time.shape == (env.num_envs, 3)
    assert mgr.last_contact_time.shape == (env.num_envs, 3)
    assert mgr.current_contact_time.shape == (env.num_envs, 3)


def test_build_leaves_air_time_buffers_none_when_not_tracking(env):
    env.robot = make_robot()
    env.scene = FakeScene()
    mgr = ContactManager(env, link_names=[".*_foot"])
    mgr.build()

    assert mgr.last_air_time is None
    assert mgr.current_air_time is None


"""
build() -- debug envs_idx resolution
"""


def test_build_debug_envs_idx_falls_back_to_vis_options(env):
    env.robot = make_robot()
    env.scene = FakeScene(vis_options=FakeVisOptions(rendered_envs_idx=[0, 1]))
    mgr = ContactManager(env, link_names=[".*_foot"])
    mgr.build()

    assert mgr.debug_envs_idx == [0, 1]


def test_build_debug_envs_idx_falls_back_to_every_env(env):
    env.robot = make_robot()
    env.scene = FakeScene(vis_options=None)
    mgr = ContactManager(env, link_names=[".*_foot"])
    mgr.build()

    assert mgr.debug_envs_idx == list(range(env.num_envs))


def test_build_debug_envs_idx_prefers_the_deprecated_cfg_value(env):
    env.robot = make_robot()
    env.scene = FakeScene(vis_options=FakeVisOptions(rendered_envs_idx=[0, 1]))
    with pytest.warns(DeprecationWarning, match="envs_idx"):
        mgr = ContactManager(
            env, link_names=[".*_foot"], debug_visualizer_cfg={"envs_idx": [1]}
        )
    mgr.build()

    assert mgr.debug_envs_idx == [1]


def test_build_debug_envs_idx_rejects_envs_that_are_not_rendered(env):
    env.robot = make_robot()
    env.scene = FakeScene(vis_options=FakeVisOptions(rendered_envs_idx=[0, 1]))
    with pytest.warns(DeprecationWarning, match="envs_idx"):
        mgr = ContactManager(
            env, link_names=[".*_foot"], debug_visualizer_cfg={"envs_idx": [3]}
        )
    with pytest.raises(ValueError, match="not rendered"):
        mgr.build()


"""
has_made_contact / has_broken_contact
"""


def test_has_made_contact_requires_track_air_time(env):
    env.robot = make_robot()
    env.scene = FakeScene()
    mgr = ContactManager(env, link_names=[".*_foot"])
    mgr.build()

    with pytest.raises(RuntimeError, match="track air time"):
        mgr.has_made_contact(dt=0.02)


def test_has_made_contact_true_within_the_time_window(env):
    env.robot = make_robot()
    env.scene = FakeScene()
    mgr = ContactManager(env, link_names=[".*_foot"], track_air_time=True)
    mgr.build()
    mgr.current_contact_time = torch.tensor([[0.01, 0.0, 0.05]])

    result = mgr.has_made_contact(dt=0.02)

    assert result.tolist() == [[True, False, False]]


def test_has_broken_contact_requires_track_air_time(env):
    env.robot = make_robot()
    env.scene = FakeScene()
    mgr = ContactManager(env, link_names=[".*_foot"])
    mgr.build()

    with pytest.raises(RuntimeError, match="track air time"):
        mgr.has_broken_contact(dt=0.02)


def test_has_broken_contact_true_within_the_time_window(env):
    env.robot = make_robot()
    env.scene = FakeScene()
    mgr = ContactManager(env, link_names=[".*_foot"], track_air_time=True)
    mgr.build()
    mgr.current_air_time = torch.tensor([[0.01, 0.0, 0.05]])

    result = mgr.has_broken_contact(dt=0.02)

    assert result.tolist() == [[True, False, False]]


"""
get_contact_forces
"""


def test_get_contact_forces_for_a_single_link(env):
    env.robot = make_robot()
    env.scene = FakeScene()
    mgr = ContactManager(env, link_names=[".*_foot"])
    mgr.build()
    mgr.contacts = torch.tensor([[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]])

    assert torch.equal(mgr.get_contact_forces(101), torch.tensor([[[2.0, 0.0, 0.0]]]))


def test_get_contact_forces_for_a_list_of_links(env):
    env.robot = make_robot()
    env.scene = FakeScene()
    mgr = ContactManager(env, link_names=[".*_foot"])
    mgr.build()
    mgr.contacts = torch.tensor([[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]])

    result = mgr.get_contact_forces([102, 100])
    assert torch.equal(result, torch.tensor([[[3.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]))


"""
reset()
"""


def test_reset_zeros_air_time_buffers_for_the_given_envs(env):
    env.robot = make_robot()
    env.scene = FakeScene()
    mgr = ContactManager(env, link_names=[".*_foot"], track_air_time=True)
    mgr.build()
    mgr.current_air_time[:] = 1.0
    mgr.current_contact_time[:] = 1.0
    mgr.last_air_time[:] = 1.0
    mgr.last_contact_time[:] = 1.0

    mgr.reset(torch.tensor([0]))

    for buffer in (
        mgr.current_air_time,
        mgr.current_contact_time,
        mgr.last_air_time,
        mgr.last_contact_time,
    ):
        assert torch.all(buffer[0] == 0.0)
        assert torch.all(buffer[1:] == 1.0)


def test_reset_without_track_air_time_is_a_noop(env):
    env.robot = make_robot()
    env.scene = FakeScene()
    mgr = ContactManager(env, link_names=[".*_foot"])
    mgr.build()

    mgr.reset()  # must not raise -- no air-time buffers were allocated


def test_reset_is_a_noop_when_disabled(env):
    env.robot = make_robot()
    env.scene = FakeScene()
    mgr = ContactManager(env, link_names=[".*_foot"], track_air_time=True)
    mgr.build()
    mgr.current_air_time[:] = 1.0
    mgr.enabled = False

    mgr.reset()

    assert torch.all(mgr.current_air_time == 1.0)


def test_reset_defaults_to_every_env(env):
    env.robot = make_robot()
    env.scene = FakeScene()
    mgr = ContactManager(env, link_names=[".*_foot"], track_air_time=True)
    mgr.build()
    mgr.current_air_time[:] = 1.0

    mgr.reset()

    assert torch.all(mgr.current_air_time == 0.0)


"""
step() -- only the enabled/disabled gate is tested here; the contact-force
calculation itself needs a real physics scene and GPU
"""


def test_step_is_a_noop_when_disabled(env):
    env.robot = make_robot()
    env.scene = FakeScene()
    mgr = ContactManager(env, link_names=[".*_foot"], track_air_time=True)
    mgr.build()
    mgr.contacts[:] = 1.0
    mgr.enabled = False

    mgr.step()  # must not raise and must not touch any buffers

    assert torch.all(mgr.contacts == 1.0)


"""
_calculate_air_time -- pure tensor state machine over .contacts
"""


def test_calculate_air_time_is_a_noop_when_not_tracking(env):
    env.robot = make_robot()
    env.scene = FakeScene()
    mgr = ContactManager(env, link_names=[".*_foot"])
    mgr.build()

    mgr._calculate_air_time()  # must not raise, even though the buffers are None


def test_calculate_air_time_records_last_air_time_on_new_contact(env):
    env.robot = make_robot()
    env.scene = FakeScene(dt=0.02)
    mgr = ContactManager(
        env, link_names=[".*_foot"], track_air_time=True, air_time_contact_threshold=1.0
    )
    mgr.build()
    mgr.current_air_time[:] = 0.5  # was in the air
    mgr.contacts[0, 0] = torch.tensor([2.0, 0.0, 0.0])  # now above the threshold

    mgr._calculate_air_time()

    assert mgr.last_air_time[0, 0].item() == pytest.approx(0.52)  # 0.5 + dt
    assert mgr.current_air_time[0, 0].item() == 0.0  # reset now that it's in contact


def test_calculate_air_time_increments_while_not_in_contact(env):
    env.robot = make_robot()
    env.scene = FakeScene(dt=0.02)
    mgr = ContactManager(
        env, link_names=[".*_foot"], track_air_time=True, air_time_contact_threshold=1.0
    )
    mgr.build()
    mgr.current_air_time[:] = 0.5
    # contacts stay at zero -- below the threshold

    mgr._calculate_air_time()

    assert mgr.current_air_time[0, 0].item() == pytest.approx(0.52)
    assert mgr.current_contact_time[0, 0].item() == 0.0


def test_calculate_air_time_records_last_contact_time_on_detach(env):
    env.robot = make_robot()
    env.scene = FakeScene(dt=0.02)
    mgr = ContactManager(
        env, link_names=[".*_foot"], track_air_time=True, air_time_contact_threshold=1.0
    )
    mgr.build()
    mgr.current_contact_time[:] = 0.3  # was in contact
    # contacts stay at zero this step -- now below the threshold (detached)

    mgr._calculate_air_time()

    assert mgr.last_contact_time[0, 0].item() == pytest.approx(0.32)  # 0.3 + dt
    assert mgr.current_contact_time[0, 0].item() == 0.0


def test_calculate_air_time_increments_while_in_contact(env):
    env.robot = make_robot()
    env.scene = FakeScene(dt=0.02)
    mgr = ContactManager(
        env, link_names=[".*_foot"], track_air_time=True, air_time_contact_threshold=1.0
    )
    mgr.build()
    mgr.current_contact_time[:] = 0.3
    mgr.contacts[0, 0] = torch.tensor([2.0, 0.0, 0.0])  # stays above the threshold

    mgr._calculate_air_time()

    assert mgr.current_contact_time[0, 0].item() == pytest.approx(0.32)
    assert mgr.current_air_time[0, 0].item() == 0.0


"""
__repr__
"""


def test_repr_includes_the_configured_link_names(env):
    env.robot = make_robot()
    env.scene = FakeScene()
    mgr = ContactManager(env, link_names=[".*_foot"], track_air_time=True)
    assert "link_names=['.*_foot']" in repr(mgr)
    assert "track_air_time=True" in repr(mgr)


"""
Debug visualizer
"""


def test_a_ball_is_drawn_at_each_contact_above_the_force_threshold(env, debug_scene):
    env.robot = make_robot()
    debug_scene.dt = 0.02
    mgr = ContactManager(
        env,
        link_names=["FL_foot", "FR_foot"],
        debug_visualizer=True,
        debug_visualizer_cfg={"force_threshold": 1.0},
    )
    mgr.build()
    contacts = torch.zeros(env.num_envs, 2, 3)
    contacts[0, 0, 2] = 5.0  # FL_foot touches down in env 0
    contacts[1, 1, 2] = 0.5  # FR_foot brushes the ground in env 1, below the threshold
    contact_pos = torch.arange(env.num_envs * 2 * 3, dtype=torch.float32)
    contact_pos = contact_pos.reshape(env.num_envs, 2, 3)

    mgr._render_debug_visualizer(contacts, contact_pos)

    fl_ball, fr_ball = (
        marker._mesh_batch._debug_object for marker in mgr._debug_markers
    )
    assert debug_scene.shown(fl_ball) == [0]
    assert debug_scene.shown(fr_ball) == []
    assert fl_ball.poses[0, :3, 3].tolist() == contact_pos[0, 0].tolist()
