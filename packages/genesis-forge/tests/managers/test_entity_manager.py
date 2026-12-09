"""Behavior of the deprecated EntityManager: its base-frame accessors (position,
quaternion, local-frame projected gravity/velocities) and its deprecated on_reset
config items.

Uses a FakeEntity -- no Genesis scene is built. Expected values come from the real
genesis.utils.geom transform_by_quat/inv_quat, rather than re-deriving the trig by
hand.

Constructing the manager warns, which every test here but the one pinning that warning
would otherwise repeat.
"""

import math
from dataclasses import dataclass

import pytest
import torch
from genesis.utils.geom import inv_quat, transform_by_quat

from genesis_forge.managers import EntityManager
from genesis_forge.managers.config import EventMdpFn

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


class FakeEntity:
    def __init__(self, pos, quat, vel=None, ang=None):
        self._pos = pos
        self._quat = quat
        self._vel = vel if vel is not None else torch.zeros_like(pos)
        self._ang = ang if ang is not None else torch.zeros_like(pos)

    def get_pos(self):
        return self._pos

    def get_quat(self):
        return self._quat

    def get_vel(self):
        return self._vel

    def get_ang(self):
        return self._ang


def make_entity(num_envs, quat=None, vel=None, ang=None):
    if quat is None:
        quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * num_envs)
    return FakeEntity(
        pos=torch.zeros((num_envs, 3)),
        quat=quat,
        vel=vel if vel is not None else torch.zeros((num_envs, 3)),
        ang=ang if ang is not None else torch.zeros((num_envs, 3)),
    )


"""
Deprecation
"""


def test_constructing_one_warns(env):
    with pytest.warns(DeprecationWarning, match="deprecated class EntityManager"):
        EntityManager(env, entity=make_entity(env.num_envs))


"""
The base-frame accessors, which read the entity on every call
"""


def test_reading_a_value_gives_the_entitys_current_state(env):
    pos = torch.tensor([[1.0, 2.0, 3.0]] * env.num_envs)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * env.num_envs)
    entity = FakeEntity(pos=pos, quat=quat)
    mgr = EntityManager(env, entity=entity)
    mgr.build()

    assert torch.equal(mgr.base_pos, pos)
    assert torch.equal(mgr.base_quat, quat)
    assert torch.equal(mgr.inv_base_quat, inv_quat(quat))


def test_a_value_follows_the_entity(env):
    """Values are computed on demand, so a write to the entity shows up immediately."""
    entity = make_entity(env.num_envs)
    mgr = EntityManager(env, entity=entity)
    mgr.build()

    first = mgr.base_pos
    entity._pos = torch.full((env.num_envs, 3), 7.0)

    assert torch.equal(mgr.base_pos, entity._pos)
    assert not torch.equal(mgr.base_pos, first)


def test_build_builds_each_deprecated_reset_config_item(env):
    entity = make_entity(env.num_envs)

    @dataclass(kw_only=True, eq=False)
    class Counting(EventMdpFn):
        entity: object = None

        def build(self):
            self.builds = getattr(self, "builds", 0) + 1

        def __call__(self, env, envs_idx):
            pass

    fn = Counting()
    with pytest.warns(DeprecationWarning, match="on_reset"):
        mgr = EntityManager(env, entity=entity, on_reset={"pos": {"fn": fn}})
    assert getattr(fn, "builds", 0) == 0

    mgr.build()

    assert fn.builds == 1
    # The manager fills in its own entity for a config that named none
    assert fn.entity is entity


def test_the_velocities_and_gravity_follow_the_entity_as_it_moves(env):
    entity = make_entity(env.num_envs)
    mgr = EntityManager(env, entity=entity)
    mgr.build()
    mgr.get_projected_gravity()

    entity._vel = torch.full((env.num_envs, 3), 5.0)
    entity._ang = torch.full((env.num_envs, 3), 6.0)
    entity._quat = torch.tensor([[0.0, 1.0, 0.0, 0.0]] * env.num_envs)  # flipped over

    expected_gravity = torch.tensor([[0.0, 0.0, 1.0]] * env.num_envs)
    assert torch.allclose(mgr.get_projected_gravity(), expected_gravity, atol=1e-6)
    assert torch.allclose(
        mgr.get_linear_velocity(),
        transform_by_quat(entity._vel, inv_quat(entity._quat)),
        atol=1e-6,
    )
    assert torch.allclose(
        mgr.get_angular_velocity(),
        transform_by_quat(entity._ang, inv_quat(entity._quat)),
        atol=1e-6,
    )


"""
Local-frame helpers
"""


def test_get_projected_gravity_transforms_by_the_inverse_base_quat(env):
    quat = torch.tensor([[0.0, 1.0, 0.0, 0.0]] * env.num_envs)  # 180 deg about x
    entity = make_entity(env.num_envs, quat=quat)
    mgr = EntityManager(env, entity=entity)
    mgr.build()

    expected = transform_by_quat(
        torch.tensor([[0.0, 0.0, -1.0]] * env.num_envs), inv_quat(quat)
    )
    assert torch.allclose(mgr.get_projected_gravity(), expected)


def test_get_linear_velocity_transforms_the_entity_velocity(env):
    quat = torch.tensor([[0.0, 1.0, 0.0, 0.0]] * env.num_envs)
    vel = torch.tensor([[1.0, 2.0, 3.0]] * env.num_envs)
    entity = make_entity(env.num_envs, quat=quat, vel=vel)
    mgr = EntityManager(env, entity=entity)
    mgr.build()

    expected = transform_by_quat(vel, inv_quat(quat))
    assert torch.allclose(mgr.get_linear_velocity(), expected)


def test_get_angular_velocity_transforms_the_entity_angular_velocity(env):
    quat = torch.tensor([[0.0, 1.0, 0.0, 0.0]] * env.num_envs)
    ang = torch.tensor([[0.1, 0.2, 0.3]] * env.num_envs)
    entity = make_entity(env.num_envs, quat=quat, ang=ang)
    mgr = EntityManager(env, entity=entity)
    mgr.build()

    expected = transform_by_quat(ang, inv_quat(quat))
    assert torch.allclose(mgr.get_angular_velocity(), expected)


def test_heading_frame_velocities_level_out_the_tilt_and_follow_each_step(env):
    entity = make_entity(env.num_envs)
    mgr = EntityManager(env, entity=entity)
    mgr.build()

    # 90 degrees about y: pitched straight nose-down, nose pointing at world -z
    half = math.sqrt(0.5)
    entity._quat = torch.tensor([[half, 0.0, half, 0.0]] * env.num_envs)
    entity._vel = torch.tensor([[0.0, 0.0, 1.0]] * env.num_envs)
    entity._ang = torch.tensor([[0.0, 0.0, 0.5]] * env.num_envs)

    assert torch.allclose(mgr.get_linear_velocity("heading"), entity._vel, atol=1e-6)
    assert torch.allclose(mgr.get_angular_velocity("heading"), entity._ang, atol=1e-6)
    # The base frame, for contrast, sees the world's vertical as its own x
    assert torch.allclose(
        mgr.get_linear_velocity(),
        torch.tensor([[-1.0, 0.0, 0.0]] * env.num_envs),
        atol=1e-6,
    )


def test_an_unknown_velocity_frame_is_rejected(env):
    mgr = EntityManager(env, entity=make_entity(env.num_envs))
    mgr.build()

    with pytest.raises(ValueError, match="Heading"):
        mgr.get_linear_velocity("Heading")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="world"):
        mgr.get_angular_velocity("world")  # pyright: ignore[reportArgumentType]


"""
reset() -- dispatches to each deprecated on_reset config item
"""


def test_reset_forwards_to_a_plain_reset_function(env):
    entity = make_entity(env.num_envs)
    calls = []

    def my_reset(env, entity, envs_idx, offset=0.0):
        calls.append((env, entity, list(envs_idx), offset))

    mgr = EntityManager(
        env,
        entity=entity,
        on_reset={"pos": {"fn": my_reset, "params": {"offset": 1.0}}},
    )
    mgr.build()

    mgr.reset(torch.tensor([0, 2]))

    assert calls == [(env, entity, [0, 2], 1.0)]


def test_reset_forwards_to_an_event_fn_with_the_managers_entity(env):
    entity = make_entity(env.num_envs)

    @dataclass(kw_only=True, eq=False)
    class Recorder(EventMdpFn):
        entity: object = None

        def __call__(self, env, envs_idx):
            self.calls = getattr(self, "calls", []) + [(self.entity, list(envs_idx))]

    fn = Recorder()
    mgr = EntityManager(env, entity=entity, on_reset={"pos": {"fn": fn}})
    mgr.build()

    mgr.reset(torch.tensor([1, 3]))

    assert fn.entity is entity
    assert fn.calls == [(entity, [1, 3])]


def test_reset_leaves_an_event_fns_own_entity_alone(env):
    """A config that names an entity means it, even nested under a manager for
    another one, which is how one reset can touch two entities."""
    managed = make_entity(env.num_envs)
    other = make_entity(env.num_envs)

    @dataclass(kw_only=True, eq=False)
    class Recorder(EventMdpFn):
        entity: object = None

        def __call__(self, env, envs_idx):
            pass

    fn = Recorder(entity=other)
    mgr = EntityManager(env, entity=managed, on_reset={"pos": {"fn": fn}})
    mgr.build()

    assert fn.entity is other


def test_reset_defaults_to_every_env(env):
    entity = make_entity(env.num_envs)
    calls = []

    def my_reset(env, entity, envs_idx):
        calls.append([int(i) for i in envs_idx])

    mgr = EntityManager(env, entity=entity, on_reset={"pos": {"fn": my_reset}})
    mgr.build()

    mgr.reset()

    assert calls == [list(range(env.num_envs))]


def test_reset_is_a_noop_when_disabled(env):
    entity = make_entity(env.num_envs)
    calls = []

    def my_reset(env, entity, envs_idx):
        calls.append(1)

    mgr = EntityManager(env, entity=entity, on_reset={"pos": {"fn": my_reset}})
    mgr.build()
    mgr.enabled = False

    mgr.reset(torch.tensor([0]))

    assert calls == []


def test_reset_reraises_the_original_exception(env):
    entity = make_entity(env.num_envs)

    def failing_reset(env, entity, envs_idx):
        raise ValueError("boom")

    mgr = EntityManager(env, entity=entity, on_reset={"pos": {"fn": failing_reset}})
    mgr.build()

    with pytest.raises(ValueError, match="boom"):
        mgr.reset(torch.tensor([0]))
