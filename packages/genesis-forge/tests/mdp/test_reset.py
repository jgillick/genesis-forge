"""Numerical behavior of the reset functions in genesis_forge.mdp.reset."""

import math

import pytest
import torch
from helpers import built

from genesis_forge.mdp import reset


class FakeEntity:
    def __init__(self):
        self.links = []  # links_by_name_pattern iterates this
        self.pos_calls = []
        self.quat_calls = []
        self.mass_shift_calls = []
        # Where the entity starts: a different position in each of the 4 envs
        self.pos = (
            torch.tensor([[0.5, -0.5, 0.3]]).repeat(4, 1) + torch.arange(4.0)[:, None]
        )
        self.quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(4, 1)

    def get_pos(self):
        return self.pos

    def get_quat(self):
        return self.quat

    def set_pos(self, pos, envs_idx, zero_velocity=None):
        self.pos_calls.append((pos.clone(), list(envs_idx), zero_velocity))

    def set_quat(self, quat, envs_idx, zero_velocity=None):
        self.quat_calls.append((quat.clone(), list(envs_idx), zero_velocity))

    def set_mass_shift(self, mass, links_idx_local, envs_idx):
        self.mass_shift_calls.append(
            (mass.clone(), list(links_idx_local), list(envs_idx))
        )


class FakeLink:
    def __init__(self, idx_local):
        self.idx_local = idx_local


class FakeTerrainManager:
    def __init__(self, pos):
        self._pos = pos
        self.validated = []

    def validate_selection(self, selection, num=None):
        """Record the selection checked at build."""
        self.validated.append((selection, num))

    def generate_random_env_pos(
        self, envs_idx, subterrain, usable_ratio, height_offset
    ):
        """Record the call, and return the stored positions for those envs."""
        self.last_call = (list(envs_idx), subterrain, height_offset)
        self.last_usable_ratio = usable_ratio
        return self._pos[envs_idx]


"""
zero_all_dofs_velocity
"""


def test_zero_all_dofs_velocity_calls_the_entity_method(env):
    class FakeEntityWithVelocity:
        def __init__(self):
            self.calls = []

        def zero_all_dofs_velocity(self, envs_idx):
            self.calls.append(list(envs_idx))

    entity = FakeEntityWithVelocity()
    fn = built(reset.zero_all_dofs_velocity(), env, entity=entity)

    fn(env, entity, [0, 2])

    assert entity.calls == [[0, 2]]


"""
set_rotation
"""


def test_set_rotation_only_randomizes_tuple_axes(env):
    env.num_envs = 64
    entity = FakeEntity()
    fn = built(reset.set_rotation(x=0, y=(-1.0, 1.0), z=0), env, entity=entity)

    fn(env, entity, list(range(64)))

    # A pure pitch is (cos(y/2), 0, sin(y/2), 0): the x and z parts never move
    quat, envs_idx, _ = entity.quat_calls[0]
    assert envs_idx == list(range(64))
    assert torch.allclose(quat[:, [1, 3]], torch.zeros((64, 2)), atol=1e-6)
    assert len(torch.unique(quat[:, 2])) > 1


def test_set_rotation_applies_fixed_angles(env):
    entity = FakeEntity()
    fn = built(reset.set_rotation(z=math.pi / 2), env, entity=entity)

    fn(env, entity, [0])

    quat, _, _ = entity.quat_calls[0]
    half = math.sqrt(0.5)
    assert torch.allclose(quat, torch.tensor([[half, 0.0, 0.0, half]]), atol=1e-5)


"""
position
"""


def test_position_sets_pos_and_quat_for_the_given_envs(env):
    entity = FakeEntity()
    fn = built(
        reset.position(position=(1.0, 2.0, 3.0), quat=(1.0, 0.0, 0.0, 0.0)),
        env,
        entity=entity,
    )

    fn(env, entity, [1, 3])

    pos, envs_idx, zero_vel = entity.pos_calls[0]
    assert envs_idx == [1, 3]
    assert zero_vel is True
    assert torch.allclose(pos, torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]))

    quat, quat_envs_idx, _ = entity.quat_calls[0]
    assert quat_envs_idx == [1, 3]
    assert torch.allclose(
        quat, torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    )


def test_position_defaults_quat_to_the_initial_rotation(env):
    entity = FakeEntity()
    fn = built(reset.position(position=(0.0, 0.0, 0.4)), env, entity=entity)

    fn(env, entity, [0])

    pos, _, _ = entity.pos_calls[0]
    assert torch.allclose(pos, torch.tensor([[0.0, 0.0, 0.4]]))
    quat, _, _ = entity.quat_calls[0]
    assert torch.allclose(quat, torch.tensor([[0.0, 0.0, 0.0, 1.0]]))


def test_position_defaults_position_to_the_initial_position(env):
    entity = FakeEntity()
    fn = built(reset.position(quat=(1.0, 0.0, 0.0, 0.0)), env, entity=entity)

    fn(env, entity, [2])

    pos, _, _ = entity.pos_calls[0]
    assert torch.allclose(pos, torch.tensor([[2.5, 1.5, 2.3]]))
    quat, _, _ = entity.quat_calls[0]
    assert torch.allclose(quat, torch.tensor([[1.0, 0.0, 0.0, 0.0]]))


def test_position_defaults_to_each_envs_initial_pose(env):
    entity = FakeEntity()
    fn = built(reset.position(), env, entity=entity)

    fn(env, entity, [0, 2])

    pos, envs_idx, zero_vel = entity.pos_calls[0]
    assert envs_idx == [0, 2]
    assert torch.allclose(pos, torch.tensor([[0.5, -0.5, 0.3], [2.5, 1.5, 2.3]]))
    quat, _, quat_zero_vel = entity.quat_calls[0]
    assert torch.allclose(
        quat, torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
    )
    assert zero_vel is True and quat_zero_vel is True


def test_position_param_change_keeps_the_initial_pose_from_the_first_build(env):
    entity = FakeEntity()
    fn = built(reset.position(), env, entity=entity)

    # The entity moves during training, then a curriculum changes a param
    entity.pos = torch.zeros(4, 3)
    entity.quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(4, 1)
    fn.zero_velocity = False
    fn(env, entity, [1])

    pos, _, _ = entity.pos_calls[0]
    assert torch.allclose(pos, torch.tensor([[1.5, 0.5, 1.3]]))
    quat, _, _ = entity.quat_calls[0]
    assert torch.allclose(quat, torch.tensor([[0.0, 0.0, 0.0, 1.0]]))


def test_position_param_change_rebuilds_the_target(env):
    entity = FakeEntity()
    fn = built(reset.position(position=(0.0, 0.0, 0.4)), env, entity=entity)

    fn.position = (0.0, 0.0, 0.6)
    fn(env, entity, [0])

    pos, _, _ = entity.pos_calls[0]
    assert torch.allclose(pos, torch.tensor([[0.0, 0.0, 0.6]]))


"""
randomize_terrain_position
"""


def test_randomize_terrain_position_default_rotation_is_z_only(env):
    entity = FakeEntity()
    terrain = FakeTerrainManager(torch.tensor([[1.0, 2.0, 3.0]]))
    fn = built(
        reset.randomize_terrain_position(terrain_manager=terrain), env, entity=entity
    )

    assert fn.rotation == {"z": (0, 2 * math.pi)}

    fn(env, entity, [0])

    assert entity.pos_calls[0][0].tolist() == [[1.0, 2.0, 3.0]]
    assert len(entity.quat_calls) == 1  # z rotation was applied


def test_randomize_terrain_position_instances_do_not_share_the_default_dict(env):
    """The default rotation is a mutable dict, so each instance needs its own."""
    terrain = FakeTerrainManager(torch.zeros((1, 3)))
    a = built(
        reset.randomize_terrain_position(terrain_manager=terrain),
        env,
        entity=FakeEntity(),
    )
    b = built(
        reset.randomize_terrain_position(terrain_manager=terrain),
        env,
        entity=FakeEntity(),
    )

    a.rotation["z"] = (1.0, 1.0)

    assert b.rotation == {"z": (0, 2 * math.pi)}


def test_randomize_terrain_position_none_rotation_skips_quat(env):
    entity = FakeEntity()
    terrain = FakeTerrainManager(torch.zeros((1, 3)))
    fn = built(
        reset.randomize_terrain_position(terrain_manager=terrain, rotation=None),
        env,
        entity=entity,
    )

    fn(env, entity, [0])

    assert len(entity.quat_calls) == 0


def test_randomize_terrain_position_calls_subterrain_when_callable(env):
    entity = FakeEntity()
    terrain = FakeTerrainManager(torch.zeros((1, 3)))
    fn = built(
        reset.randomize_terrain_position(
            terrain_manager=terrain, subterrain=lambda: "rocky"
        ),
        env,
        entity=entity,
    )

    fn(env, entity, [0])

    assert terrain.last_call[1] == "rocky"


def test_randomize_terrain_position_validates_the_subterrain_at_build(env):
    """A list of names is checked when the function is built, not at the first reset."""
    terrain = FakeTerrainManager(torch.zeros((1, 3)))
    built(
        reset.randomize_terrain_position(
            terrain_manager=terrain, subterrain=["flat", "rough"]
        ),
        env,
        entity=FakeEntity(),
    )

    assert terrain.validated == [(["flat", "rough"], None)]


def test_randomize_terrain_position_validates_a_tensor_against_num_envs(env):
    """A per-env tensor is checked for one entry per environment."""
    terrain = FakeTerrainManager(torch.zeros((1, 3)))
    selection = torch.zeros(env.num_envs, dtype=torch.long)
    built(
        reset.randomize_terrain_position(terrain_manager=terrain, subterrain=selection),
        env,
        entity=FakeEntity(),
    )

    assert terrain.validated == [(selection, env.num_envs)]


def test_randomize_terrain_position_does_not_validate_a_callable_at_build(env):
    """A callable decides at each reset, so there's nothing to check at build."""
    terrain = FakeTerrainManager(torch.zeros((1, 3)))
    built(
        reset.randomize_terrain_position(
            terrain_manager=terrain, subterrain=lambda: "rocky"
        ),
        env,
        entity=FakeEntity(),
    )

    assert terrain.validated == []


def test_randomize_terrain_position_passes_the_usable_ratio(env):
    """The usable_ratio param reaches the terrain manager."""
    entity = FakeEntity()
    terrain = FakeTerrainManager(torch.zeros((1, 3)))
    fn = built(
        reset.randomize_terrain_position(terrain_manager=terrain, usable_ratio=0.9),
        env,
        entity=entity,
    )

    fn(env, entity, [0])

    assert terrain.last_usable_ratio == 0.9


"""
randomize_annulus_position
"""


def test_randomize_annulus_position_respects_radius_range(env):
    env.num_envs = 64
    entity = FakeEntity()
    fn = built(
        reset.randomize_annulus_position(
            radius_range=(0.5, 2.0), center=(1.0, -1.0), z=0.1
        ),
        env,
        entity=entity,
    )

    fn(env, entity, list(range(64)))

    pos, envs_idx, zero_vel = entity.pos_calls[0]
    assert envs_idx == list(range(64))
    assert zero_vel is True
    radii = torch.sqrt((pos[:, 0] - 1.0) ** 2 + (pos[:, 1] + 1.0) ** 2)
    assert torch.all(radii >= 0.5 - 1e-5)
    assert torch.all(radii <= 2.0 + 1e-5)
    assert torch.all(pos[:, 2] == 0.1)


def test_randomize_annulus_position_default_rotation_is_z_only(env):
    entity = FakeEntity()
    fn = built(
        reset.randomize_annulus_position(radius_range=(0.5, 2.0)), env, entity=entity
    )

    assert fn.rotation == {"z": (0, 2 * math.pi)}

    fn(env, entity, [0])

    assert len(entity.quat_calls) == 1


def test_randomize_annulus_position_none_rotation_skips_quat(env):
    entity = FakeEntity()
    fn = built(
        reset.randomize_annulus_position(radius_range=(0.5, 2.0), rotation=None),
        env,
        entity=entity,
    )

    fn(env, entity, [0])

    assert len(entity.quat_calls) == 0


def test_randomize_annulus_position_draws_fresh_positions_each_call(env):
    entity = FakeEntity()
    fn = built(
        reset.randomize_annulus_position(radius_range=(0.5, 2.0)), env, entity=entity
    )

    fn(env, entity, [0, 1, 2, 3])
    fn(env, entity, [0, 1, 2, 3])

    first, _, _ = entity.pos_calls[0]
    second, _, _ = entity.pos_calls[1]
    assert not torch.equal(first, second)


"""
randomize_link_mass_shift
"""


def test_randomize_link_mass_shift_raises_when_no_links_found(env):
    entity = FakeEntity()
    fn = reset.randomize_link_mass_shift(
        link_name="nonexistent_.*", mass_range=(-1.0, 1.0)
    )
    with pytest.raises(ValueError, match="No links found"):
        fn.context(env, entity=entity)
        fn.safe_build()


def test_randomize_link_mass_shift_applies_to_matched_links(env, monkeypatch):
    monkeypatch.setattr(
        "genesis_forge.mdp.reset.links_by_name_pattern",
        lambda entity, pattern: [FakeLink(2), FakeLink(5)],
    )

    entity = FakeEntity()
    fn = built(
        reset.randomize_link_mass_shift(link_name="base", mass_range=(-1.0, 1.0)),
        env,
        entity=entity,
    )

    fn(env, entity, [0, 1])

    mass, links_idx, envs_idx = entity.mass_shift_calls[0]
    assert links_idx == [2, 5]
    assert envs_idx == [0, 1]
    assert mass.shape == (2, 2)
    assert torch.all(mass >= -1.0) and torch.all(mass <= 1.0)


def test_randomize_link_mass_shift_accepts_a_list_of_patterns(env, monkeypatch):
    def fake_links_by_name_pattern(entity, pattern):
        return {
            "front": [FakeLink(2), FakeLink(3)],
            "back": [FakeLink(7)],
        }[pattern]

    monkeypatch.setattr(
        "genesis_forge.mdp.reset.links_by_name_pattern", fake_links_by_name_pattern
    )

    entity = FakeEntity()
    fn = built(
        reset.randomize_link_mass_shift(
            link_name=["front", "back"], mass_range=(-1.0, 1.0)
        ),
        env,
        entity=entity,
    )

    fn(env, entity, [0, 1])

    _, links_idx, _ = entity.mass_shift_calls[0]
    assert links_idx == [2, 3, 7]


def test_randomize_link_mass_shift_raises_when_one_of_several_patterns_matches_nothing(
    env, monkeypatch
):
    def fake_links_by_name_pattern(entity, pattern):
        return [FakeLink(2)] if pattern == "front" else []

    monkeypatch.setattr(
        "genesis_forge.mdp.reset.links_by_name_pattern", fake_links_by_name_pattern
    )

    entity = FakeEntity()
    fn = reset.randomize_link_mass_shift(
        link_name=["front", "nonexistent"], mass_range=(-1.0, 1.0)
    )
    with pytest.raises(
        ValueError, match="No links found with name/pattern 'nonexistent'"
    ):
        fn.context(env, entity=entity)
        fn.safe_build()


def test_randomize_link_mass_shift_draws_fresh_values_on_each_call(env, monkeypatch):
    """Regression guard: mass_shift used to be sliced out of a persistent buffer via
    advanced indexing, which writes to a copy and silently no-ops the randomization.
    It's now a freshly allocated tensor per call -- confirm two calls actually vary."""
    monkeypatch.setattr(
        "genesis_forge.mdp.reset.links_by_name_pattern",
        lambda entity, pattern: [FakeLink(2)],
    )

    entity = FakeEntity()
    fn = built(
        reset.randomize_link_mass_shift(link_name="base", mass_range=(-1.0, 1.0)),
        env,
        entity=entity,
    )

    fn(env, entity, [0, 1, 2, 3])
    fn(env, entity, [0, 1, 2, 3])

    first, _, _ = entity.mass_shift_calls[0]
    second, _, _ = entity.mass_shift_calls[1]
    assert not torch.equal(first, second)


def test_randomize_link_mass_shift_skips_resets_until_enough_steps_pass(
    env, monkeypatch
):
    monkeypatch.setattr(
        "genesis_forge.mdp.reset.links_by_name_pattern",
        lambda entity, pattern: [FakeLink(2)],
    )

    entity = FakeEntity()
    fn = built(
        reset.randomize_link_mass_shift(
            link_name="base", mass_range=(-1.0, 1.0), min_step_count_between_reset=10
        ),
        env,
        entity=entity,
    )

    fn(env, entity, [0, 1, 2, 3])  # step 0, first call always runs
    for step, env_id in [(5, 1), (9, 2), (10, 3), (15, 0), (20, 2)]:
        env.step_count = step
        fn(env, entity, [env_id])

    assert [envs_idx for _, _, envs_idx in entity.mass_shift_calls] == [
        [0, 1, 2, 3],
        [3],
        [2],
    ]


def test_randomize_link_mass_shift_param_change_does_not_reset_the_skip_timer(
    env, monkeypatch
):
    """A curriculum changing mass_range rebuilds the function -- that must not let
    the next reset change the mass early."""
    monkeypatch.setattr(
        "genesis_forge.mdp.reset.links_by_name_pattern",
        lambda entity, pattern: [FakeLink(2)],
    )

    entity = FakeEntity()
    fn = built(
        reset.randomize_link_mass_shift(
            link_name="base", mass_range=(-1.0, 1.0), min_step_count_between_reset=10
        ),
        env,
        entity=entity,
    )
    fn(env, entity, [0])

    fn.mass_range = (-2.0, 2.0)
    env.step_count = 5
    fn(env, entity, [1])

    assert len(entity.mass_shift_calls) == 1


@pytest.mark.parametrize("value", [-1, 1.5, "10"])
def test_randomize_link_mass_shift_rejects_an_invalid_min_step_count(
    env, monkeypatch, value
):
    monkeypatch.setattr(
        "genesis_forge.mdp.reset.links_by_name_pattern",
        lambda entity, pattern: [FakeLink(2)],
    )

    fn = reset.randomize_link_mass_shift(
        link_name="base", mass_range=(-1.0, 1.0), min_step_count_between_reset=value
    )
    with pytest.raises(ValueError, match="min_step_count_between_reset"):
        built(fn, env, entity=FakeEntity())
