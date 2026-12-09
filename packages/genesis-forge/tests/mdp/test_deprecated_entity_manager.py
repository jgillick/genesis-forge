"""
Every MDP function that still accepts the deprecated ``entity_manager`` param routes
it through ``resolve_entity``, so code written against the old API keeps working.

The functions are discovered rather than listed, so one added with the param is
covered here without anyone remembering to add it.
"""

import dataclasses
from types import SimpleNamespace

import pytest
import torch
from helpers import FakeVelCmd, built

from genesis_forge.mdp import observations, rewards, terminations
from genesis_forge.mdp.events import push_events

# Every test here hands over an entity_manager on purpose
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

# The few functions that need more than an entity before build() will run
EXTRA_PARAMS = {
    "keep_clear": {"entities": []},
    "height_scan": {"terrain_manager": SimpleNamespace()},
    "push_force": {"force": (1.0, 1.0)},
    "push_velocity": {"linear": {"x": (1.0, 1.0)}},
    "command_tracking_lin_vel": {"vel_cmd_manager": FakeVelCmd(torch.zeros((1, 3)))},
    "command_tracking_ang_vel": {"vel_cmd_manager": FakeVelCmd(torch.zeros((1, 3)))},
}


def fake_entity(label):
    """Enough of a RigidEntity for any of these functions to finish build()."""
    return SimpleNamespace(
        label=label,
        # push_velocity insists on a 6-dof free base
        base_joint=SimpleNamespace(n_dofs=6, dofs_idx_local=list(range(6))),
        # push_force applies its wrench to a link
        base_link=SimpleNamespace(name="base", idx=0, idx_local=0),
    )


def _functions_taking_an_entity_manager():
    """Every MdpFn subclass in the mdp modules that declares the deprecated param."""
    found = []
    for module in (rewards, terminations, observations, push_events):
        for name in sorted(dir(module)):
            cls = getattr(module, name)
            if not (isinstance(cls, type) and dataclasses.is_dataclass(cls)):
                continue
            if cls.__module__ != module.__name__:
                continue  # imported into the module, not defined in it
            fields = {f.name for f in dataclasses.fields(cls)}
            if "entity_manager" in fields:
                found.append(cls)
    return found


FUNCTIONS = _functions_taking_an_entity_manager()


def test_the_discovery_found_the_whole_family():
    """A guard on the sweep itself: an import break would silently empty it."""
    assert len(FUNCTIONS) >= 18


@pytest.mark.parametrize("cls", FUNCTIONS, ids=lambda c: c.__name__)
def test_a_deprecated_entity_manager_names_the_entity(cls, env):
    """The manager's entity wins over env.robot, which is what the old API promised."""
    entity = fake_entity("from the manager")
    env.robot = fake_entity("env.robot")

    fn = built(
        cls(
            entity_manager=SimpleNamespace(entity=entity),
            **EXTRA_PARAMS.get(cls.__name__, {}),
        ),
        env,
    )

    assert fn._entity is entity


@pytest.mark.parametrize("cls", FUNCTIONS, ids=lambda c: c.__name__)
def test_passing_an_entity_manager_warns(cls, env):
    """The param is deprecated, so using it has to say so, naming the function."""
    env.robot = fake_entity("env.robot")

    with pytest.warns(
        DeprecationWarning, match=f"'entity_manager' param of {cls.__name__}"
    ):
        built(
            cls(
                entity_manager=SimpleNamespace(entity=fake_entity("managed")),
                **EXTRA_PARAMS.get(cls.__name__, {}),
            ),
            env,
        )


@pytest.mark.parametrize("cls", FUNCTIONS, ids=lambda c: c.__name__)
def test_entity_wins_over_the_deprecated_entity_manager(cls, env):
    """So adding 'entity' is all it takes to migrate, whatever the manager still holds."""
    direct = fake_entity("direct")

    fn = built(
        cls(
            entity=direct,
            entity_manager=SimpleNamespace(entity=fake_entity("managed")),
            **EXTRA_PARAMS.get(cls.__name__, {}),
        ),
        env,
    )

    assert fn._entity is direct


@pytest.mark.parametrize("cls", FUNCTIONS, ids=lambda c: c.__name__)
def test_an_empty_entity_manager_falls_through_to_the_robot(cls, env):
    """
    A manager holding nothing is treated as no manager, rather than resolving to None
    and failing later with an opaque AttributeError.
    """
    robot = fake_entity("env.robot")
    env.robot = robot

    fn = built(
        cls(
            entity_manager=SimpleNamespace(entity=None),
            **EXTRA_PARAMS.get(cls.__name__, {}),
        ),
        env,
    )

    assert fn._entity is robot
