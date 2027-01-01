"""
SpecEnvironment, and the code a spec is exported as, which must build the same environment.

No simulator: Genesis's scene, and the morphs and sensors put in it, are recorded rather than
made, and so are the managers. That covers what each one is given, but not what Genesis or
the managers then do with it.
"""

import importlib.util
import types
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import genesis as gs
import pytest
import torch

from genesis_forge import managers, mjcf
from genesis_forge.managers import BaseManager
from genesis_forge.spec import Registry, Spec, SpecEnvironment, SpecError
from genesis_forge.spec import environment as environment_module
from genesis_forge.spec.codegen import class_name
from genesis_forge.spec.project import project_files


@dataclass
class Made:
    """Something Genesis would have made, by the class it was made with and what it was given."""

    name: str
    kwargs: dict[str, Any]


class Maker:
    """Stands in for a namespace of Genesis classes, like ``gs.morphs``."""

    def __getattr__(self, name: str):
        return lambda **kwargs: Made(name, kwargs)


class FakeEntity:
    def __init__(self, idx: int):
        self.idx = idx

    def get_link(self, name: str):
        if name != "base":
            raise KeyError(name)
        return SimpleNamespace(idx_local=0)


@dataclass
class FakeScene:
    """Records what goes into the scene, in order."""

    kwargs: dict[str, Any]
    added: list = field(default_factory=list)
    viewer = None

    def add_entity(self, morph, **kwargs):
        entity = FakeEntity(len(self.added))
        # An object's color is a surface, which goes with its morph
        self.added.append(("entity", (morph, kwargs) if kwargs else morph))
        return entity

    def add_sensor(self, options):
        self.added.append(("sensor", options))
        return Made("sensor", {"index": len(self.added)})

    def add_camera(self, **kwargs):
        self.added.append(("camera", kwargs))
        scene = self
        return SimpleNamespace(
            follow_entity=lambda entity: scene.added.append(("follow", entity.idx))
        )


class FakeGenesis:
    """``genesis``, as an environment module sees it: what goes into a scene is recorded."""

    def __init__(self):
        self.morphs = Maker()
        self.sensors = Maker()
        self.surfaces = Maker()
        self.scenes: list[FakeScene] = []

    def Scene(self, **kwargs):
        self.scenes.append(FakeScene(kwargs))
        return self.scenes[-1]

    def __getattr__(self, name: str):
        # Options and enums are Genesis's own
        return getattr(gs, name)


class FakeTerrainLayout:
    def __init__(self, scene, grid, **options):
        self.entity = scene.add_entity(Made("TerrainLayout", {"options": options}))
        self.grid = [[(type(c).__name__, vars(c)) for c in row] for row in grid]


@pytest.fixture
def built(monkeypatch):
    """
    Builds an environment with a fake Genesis and fake managers, returning what it made.

    The managers' signatures are what shapes their arguments, so anything that reads them,
    like the catalog or the code, has to be made before the first build.
    """
    made_managers = []

    def record(self, env, **kwargs):
        made_managers.append((self, kwargs))

    def build(
        make_env,
        module: types.ModuleType,
        sensor_names: list[str],
        object_names: tuple[str, ...] = (),
    ):
        for name in managers.__all__:
            cls = getattr(managers, name)
            if isinstance(cls, type) and issubclass(cls, BaseManager):
                monkeypatch.setattr(cls, "__init__", record)
        genesis = FakeGenesis()
        monkeypatch.setattr(module, "gs", genesis)
        monkeypatch.setattr(module, "TerrainLayout", FakeTerrainLayout, raising=False)
        made_managers.clear()
        env = make_env(num_envs=2)
        env.config()

        # What the managers were given, with what they refer to named the same in both
        labels = {id(env.robot): "robot", id(env.terrain): "terrain"}
        sensors = env.sensors if isinstance(env, SpecEnvironment) else vars(env)
        for name in sensor_names:
            labels[id(sensors[name])] = f"sensors.{name}"
        # The code has a group of one as the object, not a list
        groups = env.object_groups if isinstance(env, SpecEnvironment) else vars(env)
        for name in object_names:
            group = groups[name] if isinstance(groups[name], list) else [groups[name]]
            for i, entity in enumerate(group):
                labels[id(entity)] = f"objects.{name}[{i}]"
        for i, (manager, _) in enumerate(made_managers):
            labels[id(manager)] = f"manager {i}"
        made = [
            (type(manager).__name__, plain(kwargs, labels))
            for manager, kwargs in made_managers
        ]
        [scene] = genesis.scenes
        terrain = getattr(env, "terrain_layout", None)
        return scene, terrain.grid if terrain else None, made

    return build


def plain(value: Any, labels: dict[int, str]) -> Any:
    """A value, with tensors and objects as plain data, so two builds can be compared."""
    if id(value) in labels:
        return labels[id(value)]
    if isinstance(value, torch.Tensor):
        return ("tensor", value.dtype, value.tolist())
    if isinstance(value, dict):
        return {k: plain(v, labels) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(plain(v, labels) for v in value)
    # A manager's condition is a closure over the manager and its arguments
    if isinstance(value, types.FunctionType) and value.__closure__:
        return plain([cell.cell_contents for cell in value.__closure__], labels)
    if hasattr(value, "__dict__") and not isinstance(value, (type, types.FunctionType)):
        return (type(value).__name__, plain(vars(value), labels))
    return value


def spec_environment(spec: dict, monkeypatch) -> Callable[..., SpecEnvironment]:
    """Makes a SpecEnvironment, with its catalog read now, while the managers are real."""
    registry = Registry(spec.get("imports", []))
    monkeypatch.setattr(environment_module, "Registry", lambda imports: registry)
    return lambda num_envs: SpecEnvironment(spec, num_envs=num_envs)


def exported(spec: dict, tmp_path) -> tuple[type, types.ModuleType]:
    path = tmp_path / "environment.py"
    path.write_text(project_files(Spec.from_dict(spec))["environment.py"])
    module_spec = importlib.util.spec_from_file_location("exported_env", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return getattr(module, class_name(spec["name"])), module


def test_the_exported_code_builds_what_the_spec_does(
    everything, built, monkeypatch, tmp_path
):
    sensors = list(everything["scene"]["sensors"])
    objects = tuple(everything["scene"]["objects"])
    code_env, code_module = exported(everything, tmp_path)
    spec_env = spec_environment(everything, monkeypatch)

    spec_scene, spec_grid, spec_managers = built(
        spec_env, environment_module, sensors, objects
    )
    code_scene, code_grid, code_managers = built(
        code_env, code_module, sensors, objects
    )

    assert code_scene.kwargs == spec_scene.kwargs
    assert code_scene.added == spec_scene.added
    assert code_grid == spec_grid
    assert code_managers == spec_managers
    # The comparison covers each kind of thing, with arguments shaped by their params
    assert [kind for kind, _ in spec_scene.added] == [
        "entity", "entity", "entity", "entity", "entity", "entity", "sensor", "sensor",
        "camera", "follow",
    ]  # fmt: skip
    assert len(spec_managers) == len(everything["managers"])
    events = next(args for _, args in spec_managers if "on_interval" in args)
    assert events["on_interval"]["shove"]["interval_range_s"] == (4.0, 8.0)

    # An event given a group runs once for each object, and one given a group of one
    # takes the object itself
    on_reset = events["on_reset"]
    assert list(on_reset) == [
        "position",
        "obstacles_0",
        "obstacles_1",
        "obstacles_2",
        "goal",
        "level",
    ]
    assert [on_reset[f"obstacles_{i}"]["fn"][1]["entity"] for i in range(3)] == [
        "objects.obstacles[0]", "objects.obstacles[1]", "objects.obstacles[2]",
    ]  # fmt: skip
    assert on_reset["goal"]["fn"][1]["entity"] == "objects.goal[0]"
    # ...but a list where one's taken
    rewards = next(args for name, args in spec_managers if name == "RewardManager")
    assert rewards["cfg"]["keep_clear"]["fn"][1]["entities"] == ["objects.goal[0]"]

    assert isinstance(rewards["cfg"]["stand_still"]["when"][1], float)

    # A curriculum gets the function its event uses, not a copy of it
    curriculum = next(
        args for name, args in spec_managers if name == "CurriculumManager"
    )
    target = curriculum["cfg"]["push_harder"]["fn"][1]["target"]
    assert target == events["on_interval"]["shove"]["fn"]
    assert curriculum["cfg"]["push_harder"]["fn"][1]["iterations"] == {
        0: (5.0, 10.0), 200: (10.0, 40.0),
    }  # fmt: skip

    # The objects start in a row, and take their colors in turn
    obstacles = [
        made
        for _, made in spec_scene.added
        if isinstance(made, tuple) and made[0].name == "Box"
    ]
    assert [box[0].kwargs["pos"] for box in obstacles] == [
        (1.0, 0.0, 0.1), (1.5, 0.0, 0.1), (2.0, 0.0, 0.1),
    ]  # fmt: skip
    assert [box[1]["surface"].kwargs["color"] for box in obstacles] == [
        (1.0, 0.0, 0.0, 1.0), (0.0, 0.0, 1.0, 1.0), (1.0, 0.0, 0.0, 1.0),
    ]  # fmt: skip


def test_genesis_enums_are_named_by_member(basic, built, monkeypatch):
    scene, _, _ = built(spec_environment(basic, monkeypatch), environment_module, [])
    rigid = scene.kwargs["rigid_options"]
    assert rigid.constraint_solver == gs.constraint_solver.Newton


def test_a_sensor_on_a_link_the_robot_doesnt_have(everything, built, monkeypatch):
    everything["scene"]["sensors"]["imu"]["link"] = "tail"
    with pytest.raises(SpecError, match="no link 'tail'") as raised:
        built(spec_environment(everything, monkeypatch), environment_module, [])
    assert raised.value.where == "scene.sensors.imu"


class FakeSite:
    """A site of the robot's MJCF, as mjcf_sites gives it."""

    def as_sensor_kwargs(self):
        return {
            "entity_idx": 1,
            "link_idx_local": 3,
            "pos_offset": (0.1, 0.0, 0.02),
            "euler_offset": (0.0, 0.0, 0.0),
        }


def test_a_sensor_on_a_site_is_placed_by_it(everything, built, monkeypatch, tmp_path):
    monkeypatch.setattr(mjcf, "mjcf_sites", lambda robot: {"imu_site": FakeSite()})
    everything["scene"]["sensors"]["imu"] = {"type": "IMU", "site": "imu_site"}
    sensors = list(everything["scene"]["sensors"])
    code_env, code_module = exported(everything, tmp_path)
    spec_env = spec_environment(everything, monkeypatch)

    spec_scene, _, _ = built(spec_env, environment_module, sensors)
    code_scene, _, _ = built(code_env, code_module, sensors)

    assert code_scene.added == spec_scene.added
    imu = next(options for kind, options in spec_scene.added if kind == "sensor")
    assert imu == Made("IMU", FakeSite().as_sensor_kwargs())


def test_a_sensor_on_a_site_the_robot_doesnt_have(everything, built, monkeypatch):
    monkeypatch.setattr(mjcf, "mjcf_sites", lambda robot: {"imu_site": FakeSite()})
    everything["scene"]["sensors"]["imu"] = {"type": "IMU", "site": "chest"}
    with pytest.raises(SpecError, match="no site 'chest'") as raised:
        built(spec_environment(everything, monkeypatch), environment_module, [])
    assert raised.value.where == "scene.sensors.imu.site"


def test_managers_share_the_function_a_ref_points_to(everything, monkeypatch):
    """The curriculum has to change the reset's own function, and the reset has to read its level."""
    made = {}

    def record(self, env, **kwargs):
        made[type(self).__name__] = kwargs

    spec_env = spec_environment(everything, monkeypatch)
    for name in managers.__all__:
        cls = getattr(managers, name)
        if isinstance(cls, type) and issubclass(cls, BaseManager):
            monkeypatch.setattr(cls, "__init__", record)
    monkeypatch.setattr(environment_module, "gs", FakeGenesis())
    monkeypatch.setattr(environment_module, "TerrainLayout", FakeTerrainLayout)
    env = spec_env(num_envs=2)
    env.config()

    events = made["EventManager"]
    items = made["CurriculumManager"]["cfg"]
    assert items["push_harder"]["fn"].target is events["on_interval"]["shove"]["fn"]
    level = events["on_reset"]["level"]["fn"]
    assert level.subterrain.__self__ is items["terrain"]["fn"]


def test_the_iteration_is_counted_from_the_training_config(everything, monkeypatch):
    everything["training"]["cfg"]["num_steps_per_env"] = 32
    monkeypatch.setattr(environment_module, "gs", FakeGenesis())
    monkeypatch.setattr(environment_module, "TerrainLayout", FakeTerrainLayout)
    env = spec_environment(everything, monkeypatch)(num_envs=2)
    assert env.steps_per_iteration == 32
