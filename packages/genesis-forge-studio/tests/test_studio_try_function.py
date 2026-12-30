"""What trying a function passes it, on a stand-in for the environment."""

from types import SimpleNamespace

import pytest
import torch

from genesis_forge.managers.config import CurriculumMdpFn, MdpFn
from genesis_forge.spec import Spec, SpecError
from genesis_forge_studio.preview import try_function as tried

HEIGHT_FN = {"$fn": "rewards.base_height", "args": {"target_height": 0.3}}


@pytest.fixture
def env():
    spec = Spec.from_dict(
        {
            "schema_version": 1,
            "name": "go2",
            "scene": {"robot": {"file": "go2.urdf"}},
            "managers": [
                {
                    "id": "rewards",
                    "class": "RewardManager",
                    "args": {"cfg": {"height": {"weight": 1.0, "fn": HEIGHT_FN}}},
                }
            ],
        }
    )
    height = tried.Registry([]).function("rewards.base_height").cls(target_height=0.3)
    # A param that changes would rebuild it, which needs a robot
    height.build = lambda: None
    robot = SimpleNamespace(get_pos=lambda: torch.zeros(1, 3))
    return SimpleNamespace(
        spec=spec,
        num_envs=1,
        iteration=5,
        robot=robot,
        height=height,
        ref_targets=lambda: {"rewards.cfg.height": height},
    )


def fn_param(target: str) -> dict:
    args = {
        "target": {"$ref": target},
        "param": "target_height",
        "iterations": {"0": 0.5},
    }
    return {"$fn": "curriculum.fn_param", "args": args}


def test_a_curriculum_function_says_what_it_changed(env):
    """Its target is one that nothing in the spec refers to yet."""
    described = tried._call(fn_param("rewards.cfg.height"), {}, env)
    assert env.height.target_height == 0.5
    assert 0.5 in described["changed"].values()


def test_a_target_that_isnt_in_the_spec(env):
    with pytest.raises(
        SpecError, match="nothing in the experiment called 'rewards.cfg.x'"
    ):
        tried._call(fn_param("rewards.cfg.x"), {}, env)


def resolve_to(monkeypatch, function) -> None:
    monkeypatch.setattr(tried.Resolver, "decode", lambda *args: function)


def test_a_condition_for_terrain_levels_gets_the_envs(env, monkeypatch):
    class promote(MdpFn):
        def __call__(self, env, envs_idx):
            return torch.ones(len(envs_idx), dtype=torch.bool)

    resolve_to(monkeypatch, promote())
    described = tried._call({"$fn": "my_curriculum.promote"}, {}, env)
    assert described["shape"] == [1]
    assert described["value"] is True


def test_a_condition_that_can_do_without_the_envs(env, monkeypatch):
    class reached(MdpFn):
        def __call__(self, env, envs_idx=None):
            assert envs_idx is None
            return env.iteration >= 3

    resolve_to(monkeypatch, reached())
    described = tried._call({"$fn": "my_curriculum.reached"}, {}, env)
    assert described == {"value": "True", "dtype": "bool"}


def test_a_curriculum_function_that_runs_as_episodes_end(env, monkeypatch):
    class harder(CurriculumMdpFn):
        def __call__(self, env, envs_idx):
            self.count = len(envs_idx)

        def logging_values(self):
            return {"count": self.count}

    resolve_to(monkeypatch, harder())
    described = tried._call({"$fn": "my_curriculum.harder"}, {}, env)
    assert described == {"changed": {"count": 1.0}}
