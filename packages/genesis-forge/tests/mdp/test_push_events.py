"""Behavior of the built-in event functions, against a fake entity."""

import math
from types import SimpleNamespace

import genesis as gs
import pytest
import torch

from genesis_forge.managers import EntityManager
from genesis_forge.mdp import events

# A 90 degree rotation around the z-axis
QUAT_Z90 = [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]


class FakeSolver:
    def __init__(self):
        self.calls = []

    def apply_links_external_force(self, force, links_idx, envs_idx, ref):
        self.calls.append(("force", force.clone(), links_idx, envs_idx.tolist(), ref))

    def apply_links_external_torque(self, torque, links_idx, envs_idx):
        self.calls.append(("torque", torque.clone(), links_idx, envs_idx.tolist()))


class FakeEntity:
    def __init__(self, num_envs, n_dofs=6):
        self.links = [
            SimpleNamespace(name="base", idx=10, idx_local=0),
            SimpleNamespace(name="FL_foot", idx=11, idx_local=1),
            SimpleNamespace(name="FR_foot", idx=12, idx_local=2),
        ]
        self.base_link = self.links[0]
        self.base_joint = SimpleNamespace(
            n_dofs=n_dofs, dofs_idx_local=list(range(n_dofs))
        )
        self.solver = FakeSolver()
        self.vel = torch.ones((num_envs, 6))

    def get_quat(self, envs_idx, *, relative=True):
        # The free joint's velocity is in the solver's frame, not the user's
        assert not relative
        return torch.tensor([QUAT_Z90] * len(envs_idx))

    def get_pos(self, envs_idx):
        return torch.ones((len(envs_idx), 3))

    def get_links_pos(self, links_idx_local, envs_idx):
        return torch.full((len(envs_idx), 1, 3), float(links_idx_local[0]))

    def get_dofs_velocity(self, dofs_idx, envs_idx):
        return self.vel[envs_idx][:, dofs_idx]

    def set_dofs_velocity(self, velocity, dofs_idx, envs_idx):
        self.vel[envs_idx] = velocity


def bind(fn, env):
    fn.context(env)
    fn.safe_build()
    return fn


@pytest.fixture
def entity(env):
    return FakeEntity(env.num_envs)


def test_push_velocity_adds_to_the_current_velocity(env, entity):
    fn = bind(
        events.push_velocity(
            entity=entity, linear={"x": (0.5, 0.5)}, angular={"x": (1.0, 1.0)}
        ),
        env,
    )
    fn(env, torch.tensor([1, 3]))
    # World x is the base's -y, after a 90 degree rotation around z
    expected = torch.tensor([1.5, 1.0, 1.0, 1.0, 0.0, 1.0])
    assert torch.allclose(entity.vel[[1, 3]], expected, atol=1e-6)
    assert torch.equal(entity.vel[[0, 2]], torch.ones((2, 6)))


def test_push_velocity_requires_a_free_base(env):
    fixed_base = FakeEntity(env.num_envs, n_dofs=0)
    with pytest.raises(ValueError, match="free base"):
        bind(events.push_velocity(entity=fixed_base, linear={"x": (0, 1)}), env)


def test_push_velocity_requires_an_axis(env, entity):
    with pytest.raises(ValueError, match="at least one axis"):
        bind(events.push_velocity(entity=entity), env)
    with pytest.raises(ValueError, match="at least one axis"):
        bind(events.push_velocity(entity=entity, linear={}, angular={}), env)


def test_push_velocity_uses_changed_ranges(env, entity):
    fn = bind(events.push_velocity(entity=entity, linear={"x": (1, 1)}), env)
    fn.linear = {"y": (2, 2), "z": (3, 3)}
    fn(env, torch.tensor([0]))
    expected = torch.tensor([1.0, 3.0, 4.0, 1.0, 1.0, 1.0])
    assert torch.allclose(entity.vel[0], expected, atol=1e-6)


def test_push_force_is_horizontal_constant_and_cleared(env, entity):
    fn = bind(events.push_force(entity=entity, force=(10.0, 40.0)), env)
    envs_idx = torch.tensor([0, 2])
    fn.start(envs_idx)
    fn.step(envs_idx)
    fn.step(envs_idx)

    first, second = entity.solver.calls
    assert first[0] == "force" and first[2:] == ([10], [0, 2], "link_com")
    assert first[1].shape == (2, 1, 3)
    assert torch.equal(first[1], second[1])
    size = first[1].norm(dim=-1)
    assert ((size >= 10.0 - 1e-4) & (size <= 40.0 + 1e-4)).all()
    assert (first[1][..., 2] == 0).all()
    assert (fn.current_force[[1, 3]] == 0).all()

    fn.end(envs_idx)
    assert (fn.current_force == 0).all()


def test_push_force_with_torque(env, entity):
    fn = bind(
        events.push_force(
            entity=entity, force=(1.0, 1.0), torque=(2.0, 2.0), link_name="FL_.*"
        ),
        env,
    )
    envs_idx = torch.tensor([0, 2])
    fn.start(envs_idx)
    fn.step(envs_idx)
    _, torque = entity.solver.calls
    assert torque[0] == "torque" and torque[2] == [11]
    assert torch.allclose(torque[1].norm(dim=-1), torch.tensor(2.0))


def test_push_force_survives_a_param_change(env, entity):
    fn = bind(events.push_force(entity=entity, force=(10.0, 10.0)), env)
    fn.start(torch.tensor([0]))
    before = fn.current_force.clone()
    fn.force = (20.0, 20.0)
    assert torch.equal(fn.current_force, before)


def test_removing_the_torque_mid_push_stops_reporting_it(env, entity):
    fn = bind(
        events.push_force(entity=entity, force=(10.0, 10.0), torque=(1.0, 1.0)),
        env,
    )
    fn.start(torch.tensor([0]))
    fn.torque = None
    assert torch.count_nonzero(fn.current_torque) == 0
    assert torch.count_nonzero(fn.current_force) > 0


@pytest.mark.parametrize("name", ["nope", ".*_foot"])
def test_push_force_requires_exactly_one_link(env, entity, name):
    with pytest.raises(ValueError, match="Expected one link"):
        bind(events.push_force(entity=entity, force=(1, 1), link_name=name), env)


def test_push_force_on_genesis_1_4(env, entity, monkeypatch):
    calls = []
    frames = SimpleNamespace(link_COM="com")
    monkeypatch.setattr(gs, "link_ref_frame", frames, raising=False)
    entity.solver = SimpleNamespace(
        apply_links_external_wrench=lambda **kwargs: calls.append(kwargs)
    )
    fn = bind(events.push_force(entity=entity, force=(5.0, 5.0)), env)
    envs_idx = torch.tensor([1])
    fn.start(envs_idx)
    fn.step(envs_idx)
    assert len(calls) == 1
    assert calls[0]["links_idx"] == [10]
    assert calls[0]["ref"] == "com"
    assert calls[0]["torque"] is None
    assert torch.allclose(calls[0]["force"].norm(), torch.tensor(5.0))


def test_push_velocity_draws_an_arrow_relative_to_the_strongest_push(
    env, entity, debug_scene
):
    fn = bind(
        events.push_velocity(
            entity=entity,
            linear={"x": (0.5, 0.5)},
            debug_style={"arrow_max_length": 2.0},
        ),
        env,
    )
    envs_idx = torch.tensor([1, 3])
    fn(env, envs_idx)
    assert fn.debug_draw(envs_idx) == []

    arrow = fn._debug_arrow
    assert debug_scene.shown(arrow._head._debug_object) == [1, 3]
    # Drawn from the entity, in its environment's own coordinates
    assert torch.allclose(arrow._shaft._debug_object.poses[1, :3, 3], torch.ones(3))
    # The strongest push is drawn at full length
    vec = debug_scene.arrow_vec(arrow)[1]
    assert torch.linalg.norm(vec).item() == pytest.approx(2.0)


def test_push_force_is_drawn_after_it_ends(env, entity, debug_scene):
    fn = bind(events.push_force(entity=entity, force=(10.0, 40.0)), env)
    envs_idx = torch.tensor([0])
    fn.start(envs_idx)
    fn.end(envs_idx)
    fn.debug_draw(envs_idx)
    assert debug_scene.shown(fn._debug_arrow._head._debug_object) == [0]


def test_a_push_is_hidden_when_drawn_in_no_envs(env, entity, debug_scene):
    fn = bind(events.push_velocity(entity=entity, linear={"x": (1.0, 1.0)}), env)
    no_envs = torch.zeros(0, dtype=torch.long)
    fn.debug_draw(no_envs)
    assert debug_scene.meshes == []  # nothing is created to hide

    fn(env, torch.tensor([0]))
    fn.debug_draw(torch.tensor([0]))
    fn.debug_draw(no_envs)
    assert debug_scene.shown(fn._debug_arrow._head._debug_object) == []


def test_an_angular_push_draws_nothing(env, entity, debug_scene):
    fn = bind(events.push_velocity(entity=entity, angular={"z": (1.0, 1.0)}), env)
    fn(env, torch.tensor([0]))
    fn.debug_draw(torch.tensor([0]))
    assert debug_scene.shown(fn._debug_arrow._head._debug_object) == []


INVALID_RANGES = [(2.0, 1.0), 3.0, (1.0,), (0.0, float("inf")), ("a", "b")]


@pytest.mark.parametrize("value", INVALID_RANGES)
def test_invalid_ranges_are_rejected_when_built(env, entity, value):
    with pytest.raises(ValueError, match="force must be"):
        bind(events.push_force(entity=entity, force=value), env)
    with pytest.raises(ValueError, match="torque must be"):
        bind(events.push_force(entity=entity, force=(1, 1), torque=value), env)
    with pytest.raises(ValueError, match=r"angular\['y'\] must be"):
        bind(events.push_velocity(entity=entity, angular={"y": value}), env)


def test_an_invalid_range_is_rejected_when_changed(env, entity):
    fn = bind(events.push_force(entity=entity, force=(1.0, 2.0)), env)
    with pytest.raises(ValueError, match="force must be"):
        fn.force = (5.0, 2.0)


"""
Naming the entity to push
"""


def test_the_entity_can_be_named_directly(env, entity):
    fn = bind(events.push_velocity(entity=entity, linear={"x": (1, 1)}), env)

    assert fn._entity is entity


def test_the_entity_defaults_to_the_env_robot(env, entity):
    """Naming no entity still resolves to the robot."""
    env.robot = entity
    fn = bind(events.push_velocity(linear={"x": (1, 1)}), env)

    assert fn._entity is entity


def test_entity_wins_over_the_deprecated_entity_manager(env, entity):
    """So adding 'entity' is all it takes to migrate, whatever the manager still holds."""
    other = FakeEntity(env.num_envs)

    fn = bind(
        events.push_velocity(
            entity=other,
            entity_manager=SimpleNamespace(entity=entity),
            linear={"x": (1, 1)},
        ),
        env,
    )

    assert fn._entity is other


def test_a_manager_may_fill_in_the_entity_it_already_holds(env, entity):
    """An EntityManager's deprecated on_reset config sets `entity` on a function that
    left it out, which must not read as the caller having passed both."""
    env.robot = entity
    fn = events.push_velocity(
        entity_manager=SimpleNamespace(entity=entity), linear={"x": (1, 1)}
    )
    with pytest.warns(DeprecationWarning, match="on_reset"):
        manager = EntityManager(env, entity=entity, on_reset={"push": {"fn": fn}})
    manager.build()

    assert fn._entity is entity
