"""Writing a spec out as a project of plain Python."""

import ast
import importlib.util
import json
import re

import pytest

from genesis_forge import ManagedEnvironment
from genesis_forge.spec import Spec, SpecError
from genesis_forge.spec.codegen import class_name, export, project_files

OWN_MODULE = """
from dataclasses import dataclass

import torch

from genesis_forge.managers import MdpFn


@dataclass(kw_only=True, eq=False)
class stay_up(MdpFn):
    height: float = 0.3

    def __call__(self, env) -> torch.Tensor:
        return torch.zeros(env.num_envs)
"""


def environment_of(data: dict) -> str:
    return project_files(Spec.from_dict(data))["environment.py"]


def test_every_file_parses(everything):
    files = project_files(Spec.from_dict(everything))
    assert sorted(files) == ["environment.py", "eval.py", "pyproject.toml", "train.py"]
    for name, text in files.items():
        if name.endswith(".py"):
            ast.parse(text, name)
    assert 'name = "go2-basic"' in files["pyproject.toml"]


def test_a_name_with_quotes_and_backslashes(basic):
    name = 'my "go2" \\ """robot"""'
    basic["name"] = name
    files = project_files(Spec.from_dict(basic))
    for file_name, text in files.items():
        if file_name.endswith(".py"):
            ast.parse(text, file_name)
    description = f"Trains {name}, written from its Genesis Forge spec."
    tomllib = pytest.importorskip("tomllib")
    project = tomllib.loads(files["pyproject.toml"])["project"]
    assert project["description"] == description


def test_environment_imports_as_a_managed_environment(everything, tmp_path):
    path = tmp_path / "environment.py"
    path.write_text(environment_of(everything))
    module_spec = importlib.util.spec_from_file_location("generated_env", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    assert issubclass(module.Go2BasicEnv, ManagedEnvironment)


def test_the_scene_is_built_directly(everything):
    source = environment_of(everything)
    assert "genesis_forge.spec" not in source
    # Genesis's enums by member, rather than the name JSON has for them
    assert "constraint_solver=gs.constraint_solver.Newton" in source
    assert "sim_options=gs.options.SimOptions(dt=self.dt, substeps=2)" in source
    assert "TerrainLayout(" in source and "RandomUniform()" in source
    assert "self.terrain = self.terrain_layout.entity" in source
    assert 'link_idx_local=self.robot.get_link("base").idx_local' in source
    assert "pattern=gs.sensors.GridPattern(resolution=0.2)" in source


def test_arguments_take_the_shape_of_their_params(everything):
    source = environment_of(everything)
    # A tuple field gets a tuple, with floats where floats are expected
    assert "position=(0.0, 0.0, 0.4)" in source
    # A list stays a list
    assert 'joint_names=[".*"]' in source
    assert "kp=NoisyValue(value=20.0, noise=2.0)" in source
    # Into a config dict too, from the TypedDict its items are
    assert '"interval_range_s": (4.0, 8.0)' in source
    assert ".repeat(self.num_envs, 1)" in source


def test_references_are_attributes(everything):
    source = environment_of(everything)
    assert "entity=self.robot" in source
    assert "imu=self.imu" in source
    # `actions` is already the env's, so the manager gets another name
    assert "self.actions_manager = ObservationManager(" in source
    assert "from builtins import print" in source
    # Managers are built after what they refer to
    assert source.index("self.actuator_manager =") < source.index(
        "self.action_manager ="
    )


def test_train_py_has_the_spec_training_settings(basic):
    basic["training"]["num_envs"] = 512
    basic["training"]["video"] = None
    train = project_files(Spec.from_dict(basic))["train.py"]
    assert "default=512" in train
    assert '"class_name": "PPO"' in train
    assert "VideoWrapper" not in train
    # The studio passes these, so it can run the project as it does an example
    for arg in ("--num_envs", "--max_iterations", "--device", "--exp_name"):
        assert arg in train


@pytest.mark.parametrize("name", ["", "..", "../other"])
def test_train_py_only_clears_a_folder_in_logs(basic, name):
    basic["name"] = name
    train = project_files(Spec.from_dict(basic))["train.py"]
    (experiment_name,) = re.findall(r'^EXPERIMENT_NAME = "(.*)"$', train, re.M)
    assert re.fullmatch(r"[a-z0-9-]+", experiment_name)


def test_a_spec_with_problems_isnt_written(basic):
    basic["managers"][0]["args"]["on_reset"]["position"]["fn"]["$fn"] = "reset.nope"
    with pytest.raises(SpecError, match="reset.nope"):
        project_files(Spec.from_dict(basic))


def test_export_brings_your_own_modules_and_robot(basic, tmp_path, monkeypatch):
    spec_dir = tmp_path / "specs"
    (spec_dir / "robots").mkdir(parents=True)
    (spec_dir / "robots" / "bot.urdf").write_text("<robot/>")
    (spec_dir / "my_rewards.py").write_text(OWN_MODULE)
    monkeypatch.syspath_prepend(str(spec_dir))

    basic["imports"] = ["my_rewards"]
    basic["scene"]["robot"]["file"] = "robots/bot.urdf"
    rewards = next(m for m in basic["managers"] if m["id"] == "reward_manager")
    rewards["args"]["cfg"]["up"] = {
        "weight": 1,
        "fn": {"$fn": "my_rewards.stay_up", "args": {"height": 0.4}},
    }
    spec_path = spec_dir / "go2.json"
    spec_path.write_text(json.dumps(basic))

    out = tmp_path / "go2"
    written = export(Spec.from_dict(basic), spec_path, out)
    assert {p.name for p in written} == {
        "environment.py",
        "train.py",
        "eval.py",
        "pyproject.toml",
        "my_rewards.py",
    }
    source = (out / "environment.py").read_text()
    assert "from my_rewards import stay_up" in source
    assert "stay_up(height=0.4)" in source
    # Training runs in the project's folder, so the robot is found from there
    assert 'file="../specs/robots/bot.urdf"' in source

    with pytest.raises(FileExistsError):
        export(Spec.from_dict(basic), spec_path, out)
    export(Spec.from_dict(basic), spec_path, out, overwrite=True)


@pytest.mark.parametrize(
    "name, expected",
    [
        ("go2-basic", "Go2BasicEnv"),
        ("Animal", "AnimalEnv"),
        ("walker env", "WalkerEnv"),
        ("3 legs", "Spec3LegsEnv"),
    ],
)
def test_class_name(name, expected):
    assert class_name(name) == expected
