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


def test_the_robot_is_tried_where_it_was_built(monkeypatch, tmp_path):
    """Genesis adds the spec's placement to the base pose in an MJCF file."""
    built_pos = torch.tensor([[0.0, 0.0, 0.758]])
    built_quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]])

    class FakeRobot:
        joints = ()

        def __init__(self):
            self.pos = built_pos.clone()
            self.quat = built_quat.clone()

        def get_pos(self):
            return self.pos

        def get_quat(self):
            return self.quat

        def set_pos(self, pos):
            self.pos[:] = torch.as_tensor(pos)

        def set_quat(self, quat):
            self.quat[:] = torch.as_tensor(quat)

        def zero_all_dofs_velocity(self):
            pass

    class FakeEnvironment:
        def __init__(self, spec, num_envs):
            self.spec = Spec.from_dict(spec)
            self.robot = FakeRobot()

        def build(self):
            pass

        def reset(self):
            self.robot.pos += 1.0
            self.robot.quat[:] = torch.tensor([1.0, 0.0, 0.0, 0.0])

    seen = []

    def call(fn, spec, env):
        seen.append((env.robot.pos.clone(), env.robot.quat.clone()))
        return {}

    monkeypatch.setattr(tried, "SpecEnvironment", FakeEnvironment)
    monkeypatch.setattr(tried, "_import_only_from", lambda folder: None)
    monkeypatch.setattr(tried, "report_stage", lambda stage: None)
    monkeypatch.setattr(tried, "_call", call)
    monkeypatch.setattr(tried, "_tried", {})
    spec = {
        "schema_version": 1,
        "name": "g1",
        "scene": {"robot": {"file": "g1.xml", "pos": [0.0, 0.0, -0.035]}},
        "managers": [],
    }
    # The second try reuses the environment, after the first has moved its robot
    for _ in range(2):
        result = tried.try_function(spec, "key", str(tmp_path), HEIGHT_FN, {})
        assert result["ok"], result
    assert len(seen) == 2
    for pos, quat in seen:
        assert torch.equal(pos, built_pos)
        assert torch.equal(quat, built_quat)
