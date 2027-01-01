"""Writing a spec out as a project of plain Python."""

import ast
import importlib.util
import json
import re
import sys

import pytest

from genesis_forge import ManagedEnvironment
from genesis_forge.spec import Spec, SpecError
from genesis_forge.spec.codegen import class_name
from genesis_forge.spec.project import export, own_files, project_files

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
    assert "TerrainLayout(" in source and "RandomUniform(level=1)" in source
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
    assert '"when": self.attitude.when_level(threshold=1.0)' in source
    # `actions` is already the env's, so the manager gets another name
    assert "self.actions_manager = ObservationManager(" in source
    assert "from builtins import print" in source
    # Managers are built after what they refer to
    assert source.index("self.actuator_manager =") < source.index(
        "self.action_manager ="
    )
    assert source.index("self.attitude =") < source.index("self.reward_manager =")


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


RUNS_CODE = "exec('PWNED')"


@pytest.mark.parametrize(
    "value",
    [
        {"$ref": f"events.on_interval.shove.a if {RUNS_CODE} else 1"},
        {"$obj": "NoisyValue", "args": {f"value={RUNS_CODE}, noise": 1}},
        [1, {"$ref": f"robot.{RUNS_CODE}"}],
    ],
)
@pytest.mark.parametrize("place", ["robot", "sim", "rigid", "sensor"])
def test_options_cant_put_code_in_the_project(everything, place, value):
    """Someone else's spec can be exported without trusting it, so it can't bring any code."""
    scene = everything["scene"]
    options = {
        "robot": (scene["robot"].setdefault("options", {}), "scale"),
        "sim": (scene.setdefault("sim", {}), "gravity"),
        "rigid": (scene.setdefault("rigid", {}), "iterations"),
        "sensor": (scene["sensors"]["imu"].setdefault("options", {}), "acc_noise"),
    }
    held_in, name = options[place]
    held_in[name] = value
    with pytest.raises(SpecError, match="has to be a plain value"):
        project_files(Spec.from_dict(everything))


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


def test_names_python_wont_take(basic):
    scene = basic["scene"]
    scene["sensors"] = {
        "class": {"type": "IMU", "link": "base"},
        "2nd": {"type": "IMU", "link": "base"},
    }
    # The loop over "resets" can't name each one "reset", the module its function is from
    scene["objects"] = {"resets": {"count": 3}}
    events = next(m for m in basic["managers"] if m["class"] == "EventManager")
    events["args"].setdefault("on_reset", {})["scatter"] = {
        "fn": {
            "$fn": "reset.position",
            "args": {"entity": {"$ref": "objects.resets"}, "position": [0, 0, 1]},
        }
    }
    source = environment_of(basic)
    ast.parse(source)
    assert "self.class_sensor" in source
    assert "self._2nd_sensor" in source
    assert "for i, resets_entity in enumerate(self.resets)" in source


def test_an_emoji_in_the_name(basic):
    basic["name"] = "robot 🤖"
    files = project_files(Spec.from_dict(basic))
    # TOML has no escape for half an emoji, which JSON writes one as
    assert "Trains robot 🤖," in files["pyproject.toml"]


@pytest.mark.parametrize(
    "logger", ["wandb", {"class_name": "WandbLogWriter", "project_name": "go2"}]
)
def test_a_project_that_logs_to_wandb_depends_on_it(basic, logger):
    tomllib = pytest.importorskip("tomllib")

    def dependencies() -> list[str]:
        files = project_files(Spec.from_dict(basic))
        return tomllib.loads(files["pyproject.toml"])["project"]["dependencies"]

    basic["training"]["cfg"]["logger"] = "tensorboard"
    assert "wandb" not in dependencies()
    basic["training"]["cfg"]["logger"] = logger
    assert "wandb" in dependencies()


def test_export_brings_the_modules_yours_import(basic, tmp_path, monkeypatch):
    specs = tmp_path / "specs"
    specs.mkdir()
    (specs / "my_exported.py").write_text("import my_exported_helpers\n")
    (specs / "my_exported_helpers.py").write_text("import math\n")
    (specs / "unrelated.py").write_text("")
    monkeypatch.syspath_prepend(str(specs))
    basic["imports"] = ["my_exported"]
    export(Spec.from_dict(basic), specs / "walk.json", tmp_path / "out")
    exported = {path.name for path in (tmp_path / "out").iterdir()}
    assert {"my_exported.py", "my_exported_helpers.py"} <= exported
    assert "unrelated.py" not in exported


@pytest.mark.parametrize("name", ["", ".", "/tmp", "../other"])
def test_only_a_module_name_is_looked_for(basic, tmp_path, name):
    basic["imports"] = [name]
    basic["managers"][0]["args"]["a"] = {"$code": "no_module"}
    basic["managers"][0]["args"]["b"] = {"$code": 5}
    assert own_files(Spec.from_dict(basic), tmp_path) == []


def test_a_module_beside_a_folder_of_the_same_name(basic, tmp_path):
    """The one Python would import is the one the spec needs."""
    basic["imports"] = ["hop"]
    spec = Spec.from_dict(basic)
    folder, file = tmp_path / "hop", tmp_path / "hop.py"
    folder.mkdir()
    (folder / "robot.xml").write_text("")
    file.write_text("")
    assert own_files(spec, tmp_path) == [file]
    (folder / "__init__.py").write_text("")
    assert own_files(spec, tmp_path) == [folder]


def test_a_module_named_like_a_project_file(basic, tmp_path, monkeypatch):
    specs = tmp_path / "specs"
    specs.mkdir()
    (specs / "environment.py").write_text("")
    monkeypatch.syspath_prepend(str(specs))
    monkeypatch.delitem(sys.modules, "environment", raising=False)
    basic["imports"] = ["environment"]
    with pytest.raises(SpecError, match="rename it"):
        export(Spec.from_dict(basic), specs / "walk.json", tmp_path / "out")


def test_a_shared_function_named_like_a_module(everything):
    """Its variable can't hide the module that the other functions come from."""
    managers = {manager["id"]: manager for manager in everything["managers"]}
    rewards = next(m for m in everything["managers"] if m["class"] == "RewardManager")
    items = rewards["args"]["cfg"]
    items["rewards"] = items.pop("keep_clear")
    curriculum = managers["curriculum"]["args"]["cfg"]
    curriculum["clear_the_goal"]["fn"]["args"]["reward"] = "rewards"
    curriculum["closer"] = {
        "fn": {
            "$fn": "curriculum.fn_param",
            "args": {
                "target": {"$ref": f"{rewards['id']}.cfg.rewards"},
                "param": "clearance",
                "increment": 0.1,
            },
        }
    }
    source = environment_of(everything)
    ast.parse(source)
    assert not re.search(r"^\s+rewards = ", source, re.MULTILINE)


def test_a_shared_function_named_like_its_class(basic, tmp_path, monkeypatch):
    """The function's variable can't hide the class it's made with."""
    (tmp_path / "my_rewards.py").write_text(OWN_MODULE)
    monkeypatch.syspath_prepend(tmp_path)
    basic["imports"] = ["my_rewards"]
    rewards = next(m for m in basic["managers"] if m["class"] == "RewardManager")
    rewards["args"]["cfg"]["stay_up"] = {
        "weight": 1.0,
        "fn": {"$fn": "my_rewards.stay_up"},
    }
    basic["managers"].append(
        {
            "id": "curriculum",
            "class": "CurriculumManager",
            "args": {
                "cfg": {
                    "higher": {
                        "fn": {
                            "$fn": "curriculum.fn_param",
                            "args": {
                                "target": {"$ref": "reward_manager.cfg.stay_up"},
                                "param": "height",
                                "iterations": {"10": 0.5},
                            },
                        }
                    }
                }
            },
        }
    )

    code = environment_of(basic)

    assigned = re.search(r"^        (\w+) = (\S+)\(", code, re.MULTILINE)
    variable, made_with = assigned.groups()
    assert variable != made_with
    assert f"target={variable}," in code
    assert "iterations={10: 0.5}," in code


@pytest.mark.parametrize("steps", [48, None])
def test_the_scripts_count_iterations(basic, steps):
    basic["training"]["cfg"].pop("num_steps_per_env", None)
    if steps is not None:
        basic["training"]["cfg"]["num_steps_per_env"] = steps
    files = project_files(Spec.from_dict(basic))
    # Without a setting, rsl_rl's config has none to read
    in_train = 'TRAINING_CFG["num_steps_per_env"]' if steps else "24"
    in_eval = 'cfg["num_steps_per_env"]' if steps else "24"
    assert f"steps_per_iteration={in_train}" in files["train.py"]
    assert f"steps_per_iteration={in_eval}" in files["eval.py"]
