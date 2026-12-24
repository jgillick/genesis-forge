"""Numerical behavior of the reset functions in genesis_forge.mdp.reset."""

import math
from dataclasses import dataclass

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
    def __init__(self, idx_local, name="base"):
        self.idx_local = idx_local
        self.name = name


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

    def generate_center_env_pos(self, envs_idx, subterrain, height_offset):
        """Record the call, and return the stored positions for those envs."""
        self.last_call = (list(envs_idx), subterrain, height_offset)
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
    fn = built(reset.zero_all_dofs_velocity(entity=entity), env)

    fn(env, [0, 2])

    assert entity.calls == [[0, 2]]


"""
set_rotation
"""


def test_set_rotation_only_randomizes_tuple_axes(env):
    env.num_envs = 64
    entity = FakeEntity()
    fn = built(reset.set_rotation(x=0, y=(-1.0, 1.0), z=0, entity=entity), env)

    fn(env, list(range(64)))

    # A pure pitch is (cos(y/2), 0, sin(y/2), 0): the x and z parts never move
    quat, envs_idx, _ = entity.quat_calls[0]
    assert envs_idx == list(range(64))
    assert torch.allclose(quat[:, [1, 3]], torch.zeros((64, 2)), atol=1e-6)
    assert len(torch.unique(quat[:, 2])) > 1


def test_set_rotation_applies_fixed_angles(env):
    entity = FakeEntity()
    fn = built(reset.set_rotation(z=math.pi / 2, entity=entity), env)

    fn(env, [0])

    quat, _, _ = entity.quat_calls[0]
    half = math.sqrt(0.5)
    assert torch.allclose(quat, torch.tensor([[half, 0.0, 0.0, half]]), atol=1e-5)


"""
position
"""


def test_position_sets_pos_and_quat_for_the_given_envs(env):
    entity = FakeEntity()
    fn = built(
        reset.position(
            position=(1.0, 2.0, 3.0), quat=(1.0, 0.0, 0.0, 0.0), entity=entity
        ),
        env,
    )

    fn(env, [1, 3])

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
    fn = built(reset.position(position=(0.0, 0.0, 0.4), entity=entity), env)

    fn(env, [0])

    pos, _, _ = entity.pos_calls[0]
    assert torch.allclose(pos, torch.tensor([[0.0, 0.0, 0.4]]))
    quat, _, _ = entity.quat_calls[0]
    assert torch.allclose(quat, torch.tensor([[0.0, 0.0, 0.0, 1.0]]))


def test_position_defaults_position_to_the_initial_position(env):
    entity = FakeEntity()
    fn = built(reset.position(quat=(1.0, 0.0, 0.0, 0.0), entity=entity), env)

    fn(env, [2])

    pos, _, _ = entity.pos_calls[0]
    assert torch.allclose(pos, torch.tensor([[2.5, 1.5, 2.3]]))
    quat, _, _ = entity.quat_calls[0]
    assert torch.allclose(quat, torch.tensor([[1.0, 0.0, 0.0, 0.0]]))


def test_position_defaults_to_each_envs_initial_pose(env):
    entity = FakeEntity()
    fn = built(reset.position(entity=entity), env)

    fn(env, [0, 2])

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
    fn = built(reset.position(entity=entity), env)

    # The entity moves during training, then a curriculum changes a param
    entity.pos = torch.zeros(4, 3)
    entity.quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(4, 1)
    fn.zero_velocity = False
    fn(env, [1])

    pos, _, _ = entity.pos_calls[0]
    assert torch.allclose(pos, torch.tensor([[1.5, 0.5, 1.3]]))
    quat, _, _ = entity.quat_calls[0]
    assert torch.allclose(quat, torch.tensor([[0.0, 0.0, 0.0, 1.0]]))


def test_position_param_change_rebuilds_the_target(env):
    entity = FakeEntity()
    fn = built(reset.position(position=(0.0, 0.0, 0.4), entity=entity), env)

    fn.position = (0.0, 0.0, 0.6)
    fn(env, [0])

    pos, _, _ = entity.pos_calls[0]
    assert torch.allclose(pos, torch.tensor([[0.0, 0.0, 0.6]]))


"""
randomize_terrain_position
"""


def test_randomize_terrain_position_default_rotation_is_z_only(env):
    entity = FakeEntity()
    terrain = FakeTerrainManager(torch.tensor([[1.0, 2.0, 3.0]]))
    fn = built(
        reset.randomize_terrain_position(terrain_manager=terrain, entity=entity), env
    )

    assert fn.rotation == {"z": (0, 2 * math.pi)}

    fn(env, [0])

    assert entity.pos_calls[0][0].tolist() == [[1.0, 2.0, 3.0]]
    assert len(entity.quat_calls) == 1  # z rotation was applied


def test_randomize_terrain_position_instances_do_not_share_the_default_dict(env):
    """The default rotation is a mutable dict, so each instance needs its own."""
    terrain = FakeTerrainManager(torch.zeros((1, 3)))
    a = built(
        reset.randomize_terrain_position(terrain_manager=terrain, entity=FakeEntity()),
        env,
    )
    b = built(
        reset.randomize_terrain_position(terrain_manager=terrain, entity=FakeEntity()),
        env,
    )

    a.rotation["z"] = (1.0, 1.0)

    assert b.rotation == {"z": (0, 2 * math.pi)}


def test_randomize_terrain_position_none_rotation_skips_quat(env):
    entity = FakeEntity()
    terrain = FakeTerrainManager(torch.zeros((1, 3)))
    fn = built(
        reset.randomize_terrain_position(
            terrain_manager=terrain, rotation=None, entity=entity
        ),
        env,
    )

    fn(env, [0])

    assert len(entity.quat_calls) == 0


def test_randomize_terrain_position_calls_subterrain_when_callable(env):
    entity = FakeEntity()
    terrain = FakeTerrainManager(torch.zeros((1, 3)))
    fn = built(
        reset.randomize_terrain_position(
            terrain_manager=terrain, subterrain=lambda: "rocky", entity=entity
        ),
        env,
    )

    fn(env, [0])

    assert terrain.last_call[1] == "rocky"


def test_randomize_terrain_position_validates_the_subterrain_at_build(env):
    """A list of names is checked when the function is built, not at the first reset."""
    terrain = FakeTerrainManager(torch.zeros((1, 3)))
    built(
        reset.randomize_terrain_position(
            terrain_manager=terrain, subterrain=["flat", "rough"], entity=FakeEntity()
        ),
        env,
    )

    assert terrain.validated == [(["flat", "rough"], None)]


def test_randomize_terrain_position_validates_a_tensor_against_num_envs(env):
    """A per-env tensor is checked for one entry per environment."""
    terrain = FakeTerrainManager(torch.zeros((1, 3)))
    selection = torch.zeros(env.num_envs, dtype=torch.long)
    built(
        reset.randomize_terrain_position(
            terrain_manager=terrain, subterrain=selection, entity=FakeEntity()
        ),
        env,
    )

    assert terrain.validated == [(selection, env.num_envs)]


def test_randomize_terrain_position_does_not_validate_a_callable_at_build(env):
    """A callable decides at each reset, so there's nothing to check at build."""
    terrain = FakeTerrainManager(torch.zeros((1, 3)))
    built(
        reset.randomize_terrain_position(
            terrain_manager=terrain, subterrain=lambda: "rocky", entity=FakeEntity()
        ),
        env,
    )

    assert terrain.validated == []


def test_randomize_terrain_position_passes_the_usable_ratio(env):
    """The usable_ratio param reaches the terrain manager."""
    entity = FakeEntity()
    terrain = FakeTerrainManager(torch.zeros((1, 3)))
    fn = built(
        reset.randomize_terrain_position(
            terrain_manager=terrain, usable_ratio=0.9, entity=entity
        ),
        env,
    )

    fn(env, [0])

    assert terrain.last_usable_ratio == 0.9


"""
subterrain_center
"""


def test_subterrain_center_places_the_entity_where_the_terrain_manager_says(env):
    entity = FakeEntity()
    terrain = FakeTerrainManager(torch.tensor([[1.0, 2.0, 3.0]]))
    fn = built(
        reset.subterrain_center(
            terrain_manager=terrain,
            subterrain="stairs",
            height_offset=0.4,
            entity=entity,
        ),
        env,
    )

    fn(env, [0])

    assert terrain.last_call == ([0], "stairs", 0.4)
    assert entity.pos_calls[0][0].tolist() == [[1.0, 2.0, 3.0]]


def test_a_custom_terrain_placement_only_generates_the_positions(env):
    @dataclass(kw_only=True, eq=False)
    class beside_center(reset.TerrainPlacementEventMdpFn):
        def generate_positions(self, envs_idx, subterrain):
            pos = self.terrain_manager.generate_center_env_pos(
                envs_idx=envs_idx,
                subterrain=subterrain,
                height_offset=self.height_offset,
            )
            pos[:, 0] += 1.0
            return pos

    entity = FakeEntity()
    terrain = FakeTerrainManager(torch.tensor([[1.0, 2.0, 3.0]]))
    fn = built(
        beside_center(terrain_manager=terrain, subterrain="stairs", entity=entity), env
    )

    fn(env, [0])

    assert entity.pos_calls[0][0].tolist() == [[2.0, 2.0, 3.0]]
    assert len(entity.quat_calls) == 1


def test_subterrain_center_default_rotation_is_z_only(env):
    entity = FakeEntity()
    terrain = FakeTerrainManager(torch.zeros((1, 3)))
    fn = built(reset.subterrain_center(terrain_manager=terrain, entity=entity), env)

    assert fn.rotation == {"z": (0, 2 * math.pi)}

    fn(env, [0])

    assert len(entity.quat_calls) == 1


def test_subterrain_center_calls_subterrain_when_callable(env):
    """A terrain curriculum passes its subterrain() method, called on every reset."""
    terrain = FakeTerrainManager(torch.zeros((1, 3)))
    fn = built(
        reset.subterrain_center(
            terrain_manager=terrain, subterrain=lambda: "rocky", entity=FakeEntity()
        ),
        env,
    )

    fn(env, [0])

    assert terrain.last_call[1] == "rocky"
    assert terrain.validated == []


def test_subterrain_center_validates_the_subterrain_at_build(env):
    terrain = FakeTerrainManager(torch.zeros((1, 3)))
    built(
        reset.subterrain_center(
            terrain_manager=terrain, subterrain=["flat", "rough"], entity=FakeEntity()
        ),
        env,
    )

    assert terrain.validated == [(["flat", "rough"], None)]


"""
randomize_annulus_position
"""


def test_randomize_annulus_position_respects_radius_range(env):
    env.num_envs = 64
    entity = FakeEntity()
    fn = built(
        reset.randomize_annulus_position(
            radius_range=(0.5, 2.0), center=(1.0, -1.0), z=0.1, entity=entity
        ),
        env,
    )

    fn(env, list(range(64)))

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
        reset.randomize_annulus_position(radius_range=(0.5, 2.0), entity=entity), env
    )

    assert fn.rotation == {"z": (0, 2 * math.pi)}

    fn(env, [0])

    assert len(entity.quat_calls) == 1


def test_randomize_annulus_position_none_rotation_skips_quat(env):
    entity = FakeEntity()
    fn = built(
        reset.randomize_annulus_position(
            radius_range=(0.5, 2.0), rotation=None, entity=entity
        ),
        env,
    )

    fn(env, [0])

    assert len(entity.quat_calls) == 0


def test_randomize_annulus_position_draws_fresh_positions_each_call(env):
    entity = FakeEntity()
    fn = built(
        reset.randomize_annulus_position(radius_range=(0.5, 2.0), entity=entity), env
    )

    fn(env, [0, 1, 2, 3])
    fn(env, [0, 1, 2, 3])

    first, _, _ = entity.pos_calls[0]
    second, _, _ = entity.pos_calls[1]
    assert not torch.equal(first, second)


"""
relative_position -- one reset event reading one entity and writing another
"""


class FakeEntityWithPos(FakeEntity):
    def __init__(self, pos):
        super().__init__()
        self._pos = pos

    def get_pos(self, envs_idx=None):
        return self._pos if envs_idx is None else self._pos[envs_idx]


def test_relative_position_offsets_from_the_other_entitys_position(env):
    duck = FakeEntityWithPos(torch.tensor([[1.0, 2.0, 0.3]] * env.num_envs))
    ball = FakeEntity()
    fn = built(
        reset.relative_position(
            relative_to=duck, offset={"x": 0.3, "z": 0.05}, entity=ball
        ),
        env,
    )

    fn(env, torch.tensor([0, 2]))

    pos, envs_idx, _ = ball.pos_calls[0]
    assert envs_idx == [0, 2]
    assert torch.allclose(pos, torch.tensor([[1.3, 2.0, 0.35]] * 2))


def test_relative_position_randomizes_a_tuple_axis_per_env(env):
    duck = FakeEntityWithPos(torch.zeros((env.num_envs, 3)))
    ball = FakeEntity()
    fn = built(
        reset.relative_position(
            relative_to=duck, offset={"x": (0.25, 0.4)}, entity=ball
        ),
        env,
    )

    fn(env, env.all_envs_idx)

    pos, _, _ = ball.pos_calls[0]
    assert ((pos[:, 0] >= 0.25) & (pos[:, 0] <= 0.4)).all()
    assert len(pos[:, 0].unique()) > 1
    assert torch.allclose(pos[:, 1:], torch.zeros((env.num_envs, 2)))


def test_relative_position_follows_the_other_entity_as_it_moves(env):
    """It reads the position at call time, which is why config order matters: the
    entity it measures from has to have been placed already."""
    duck = FakeEntityWithPos(torch.zeros((env.num_envs, 3)))
    ball = FakeEntity()
    fn = built(
        reset.relative_position(relative_to=duck, offset={"x": 0.5}, entity=ball), env
    )

    fn(env, torch.tensor([0]))
    duck._pos = torch.tensor([[10.0, 0.0, 0.0]] * env.num_envs)
    fn(env, torch.tensor([0]))

    assert torch.allclose(ball.pos_calls[0][0], torch.tensor([[0.5, 0.0, 0.0]]))
    assert torch.allclose(ball.pos_calls[1][0], torch.tensor([[10.5, 0.0, 0.0]]))


def test_relative_position_places_the_env_robot_by_default(env):
    """The entity being placed defaults to the robot, like the other reset functions."""
    robot = FakeEntity()
    env.robot = robot

    fn = built(
        reset.relative_position(relative_to=FakeEntity(), offset={"x": 0.5}), env
    )

    assert fn._entity is robot


def test_relative_position_needs_an_entity_to_measure_from(env):
    fn = reset.relative_position(
        relative_to=None, offset={"x": 0.5}, entity=FakeEntity()
    )

    with pytest.raises(ValueError, match="relative_to"):
        built(fn, env, entity=FakeEntity())


"""
Deprecated names
"""


def test_the_old_link_mass_shift_name_still_works(env):
    """It moved to the randomize module, and renamed link_name to link_names."""
    entity = FakeEntity()
    entity.links = [FakeLink(0)]

    with pytest.deprecated_call(match="randomize.link_mass_shift"):
        fn = reset.randomize_link_mass_shift(
            link_name="base", mass_range=(-1.0, 1.0), entity=FakeEntity()
        )

    built(fn, env, entity=entity)
    fn(env, [0, 1])

    _, links_idx, envs_idx = entity.mass_shift_calls[0]
    assert links_idx == [0]
    assert envs_idx == [0, 1]


def test_the_old_link_mass_shift_name_takes_the_new_param_too(env):
    entity = FakeEntity()
    entity.links = [FakeLink(0)]

    with pytest.deprecated_call():
        fn = reset.randomize_link_mass_shift(
            link_names="base", mass_range=(-1.0, 1.0), entity=FakeEntity()
        )

    built(fn, env, entity=entity)
    fn(env, [0, 1])

    _, links_idx, _ = entity.mass_shift_calls[0]
    assert links_idx == [0]


def test_the_old_link_mass_shift_name_needs_a_link(env):
    """It took `link_name` as a required param, so leaving it out targeted no links. The
    class it now wraps defaults to every link, which would shift the whole robot's
    mass."""
    entity = FakeEntity()
    entity.links = [FakeLink(0)]

    with pytest.deprecated_call():
        fn = reset.randomize_link_mass_shift(mass_range=(-1.0, 1.0), entity=entity)

    with pytest.raises(ValueError, match="needs 'link_name'"):
        built(fn, env, entity=entity)


def test_relative_position_randomizes_a_range_written_as_a_list(env):
    """A range is documented as a tuple, but a list is the easy slip to make, and it
    used to fall through to the branch that assigns the value outright."""
    duck = FakeEntityWithPos(torch.zeros((env.num_envs, 3)))
    ball = FakeEntity()
    fn = built(
        reset.relative_position(
            relative_to=duck, offset={"x": [0.25, 0.4]}, entity=ball
        ),
        env,
    )

    fn(env, env.all_envs_idx)

    pos, _, _ = ball.pos_calls[0]
    assert ((pos[:, 0] >= 0.25) & (pos[:, 0] <= 0.4)).all()
    assert len(pos[:, 0].unique()) > 1
