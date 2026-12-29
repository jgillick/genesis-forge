"""The JSON spec: reading it, checking it, and decoding its arguments. Nothing is built."""

import copy
import json
import sys
from dataclasses import dataclass

import pytest
import torch

from genesis_forge.managers import MdpFn
from genesis_forge.managers.actuator.noisy_value import NoisyValue
from genesis_forge.mdp import reset, rewards
from genesis_forge.spec import (
    Registry,
    Resolver,
    Spec,
    SpecError,
    manager_order,
    validate,
)
from genesis_forge.spec.refs import iter_refs
from genesis_forge.spec.schema import ObjectSpec
from genesis_forge.spec.type_hints import ref_kinds


def errors_for(data: dict, registry: Registry) -> list[str]:
    return [str(e) for e in validate(Spec.from_dict(data), registry)]


@dataclass(kw_only=True, eq=False)
class custom_reward(MdpFn):
    """A reward from outside the library, for the imports tests."""

    scale: float = 1.0

    def __call__(self, env):
        return torch.zeros(env.num_envs)


"""
Reading
"""


def test_basic_spec_round_trips(basic):
    spec = Spec.from_dict(basic)
    assert Spec.from_dict(spec.to_dict()).to_dict() == spec.to_dict()
    assert Spec.from_json(spec.to_json()).to_dict() == spec.to_dict()


def test_defaults_fill_in_a_minimal_spec():
    spec = Spec.from_dict(
        {
            "schema_version": 1,
            "name": "tiny",
            "scene": {"robot": {"file": "robot.urdf"}},
        }
    )
    assert spec.scene.terrain.type == "plane"
    assert spec.scene.camera is not None
    assert spec.training.video is not None
    assert spec.managers == []


def test_null_turns_off_the_camera_and_video():
    spec = Spec.from_dict(
        {
            "schema_version": 1,
            "name": "tiny",
            "scene": {"robot": {"file": "robot.urdf"}, "camera": None},
            "training": {"video": None},
        }
    )
    assert spec.scene.camera is None
    assert spec.training.video is None


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda d: d.update(schema_version=99), "schema_version 99"),
        (lambda d: d["managers"][1].update(id="events"), "duplicate manager id"),
        (lambda d: d["managers"][0].update(id="robot"), "reserved"),
        (lambda d: d["managers"][0].update(id="not an id"), "Python identifier"),
        (lambda d: d["scene"]["robot"].update(morph="SDF"), "URDF or MJCF"),
        (lambda d: d["scene"]["robot"].update(pos=[0, 0]), "list of 3 numbers"),
        (lambda d: d["scene"]["sim"].update(dt=0.01), "env.dt"),
        (lambda d: d["env"].update(dt=0), "positive"),
        (lambda d: d["training"].update(runner="skrl"), "rsl_rl"),
    ],
)
def test_malformed_specs_are_refused(basic, change, message):
    change(basic)
    with pytest.raises(SpecError, match=message):
        Spec.from_dict(basic)


@pytest.mark.parametrize(
    "change, where",
    [
        (lambda d: d["env"].update(dt="0.02"), "env.dt"),
        (lambda d: d["training"].update(num_envs=None), "training.num_envs"),
        (lambda d: d["training"].update(video={"fps": 30}), "training.video"),
        (lambda d: d["scene"]["robot"].update(pos=[0, "up", 0]), "scene.robot.pos"),
    ],
)
def test_values_of_the_wrong_type_are_refused_where_they_are(basic, change, where):
    change(basic)
    with pytest.raises(SpecError) as raised:
        Spec.from_dict(basic)
    assert raised.value.where == where


def test_a_flat_terrain_grid_is_one_row():
    spec = Spec.from_dict(
        {
            "schema_version": 1,
            "name": "rough",
            "scene": {
                "robot": {"file": "robot.urdf"},
                "terrain": {
                    "type": "layout",
                    "grid": [{"type": "Flat"}, {"type": "Wave"}],
                },
            },
        }
    )
    assert [[cell["type"] for cell in row] for row in spec.scene.terrain.grid] == [
        ["Flat", "Wave"]
    ]


"""
Registry
"""


def test_registry_lists_the_library(registry):
    assert {"RewardManager", "ActuatorManager", "EventManager"} <= set(
        registry.managers
    )
    assert "BaseManager" not in registry.managers
    assert registry.managers["PositionActionManager"].type == "action"
    assert registry.functions["rewards.base_height"].category == "reward"
    assert registry.functions["events.push_force"].category == "duration_event"
    # A reset is an event, which the EventManager runs on reset
    assert registry.functions["reset.position"].category == "event"
    assert registry.functions["randomize.friction"].category == "event"
    # Capitalized bases the modules share are not functions a spec can use
    assert "events.PushEvent" not in registry.functions
    assert "Flat" in registry.subterrains
    # The scene and the grid aren't options, so the catalog leaves them out
    layout_params = registry.to_dict()["terrain_layout"]["params"]
    assert "subterrain_size" in layout_params
    assert not {"scene", "grid"} & set(layout_params)


def test_a_dict_with_known_keys_lists_them(registry):
    """The studio shows a field for each one, instead of asking for its name."""
    offset = registry.functions["reset.relative_position"].params["offset"].schema
    assert list(offset["properties"]) == ["x", "y", "z"]
    rotation = registry.functions["reset.subterrain_center"].params["rotation"].schema
    assert list(rotation["anyOf"][0]["properties"]) == ["x", "y", "z"]


def test_registry_lists_the_curriculum(registry):
    assert registry.managers["CurriculumManager"].type == "curriculum"
    assert registry.functions["curriculum.reward_weight"].category == "curriculum"
    assert registry.functions["curriculum.reward_at_least"].category == "condition"

    level = registry.functions["curriculum.terrain_level"]
    assert level.category == "curriculum"
    assert level.methods == ["subterrain"]
    assert level.params["promote"].schema == {"anyOf": [{"x-fn": "condition"}]}

    # A param that takes a function the managers use is a $ref, not a new function
    target = registry.functions["curriculum.fn_param"].params["target"]
    assert target.schema == {"x-ref": ["MdpFn"]}
    # Only the curriculum's `when` is a condition; the events' takes any function
    items = registry.managers["CurriculumManager"].params["cfg"].schema
    item = items["additionalProperties"]["properties"]
    assert item["fn"] == {"x-fn": "curriculum"}
    assert item["when"] == {"x-fn": "condition"}


def test_registry_lists_the_conditions_managers_make(registry):
    velocity = registry.managers["VelocityCommandManager"].conditions
    assert list(velocity) == ["when_moving", "when_stopped"]
    threshold = velocity["when_stopped"].params["threshold"]
    assert threshold.default == 0.0025 and "considered stopped" in threshold.doc
    assert not registry.managers["ActuatorManager"].conditions

    items = registry.managers["RewardManager"].params["cfg"].schema
    when = items["additionalProperties"]["properties"]["when"]
    assert when == {"anyOf": [{"x-ref": ["condition"]}, {"x-fn": "any"}]}


def test_a_manager_with_a_type_checking_hint_is_still_listed(tmp_path, monkeypatch):
    (tmp_path / "lazy_manager.py").write_text(
        "from collections.abc import Callable\n"
        "from typing import TYPE_CHECKING\n"
        "import torch\n"
        "from genesis_forge.genesis_env import GenesisEnv\n"
        "from genesis_forge.managers import VelocityCommandManager\n"
        "if TYPE_CHECKING:\n"
        "    from somewhere import Gait\n"
        "class LazyManager(VelocityCommandManager):\n"
        "    def set_gait(self, gait: 'Gait') -> None: ...\n"
        "    def when_fast(self) -> Callable[[GenesisEnv], torch.Tensor]: ...\n"
        "    @staticmethod\n"
        "    def when_static() -> Callable[[GenesisEnv], torch.Tensor]: ...\n"
        # Python 3.14 only evaluates a hint without quotes when it's read
        + ("    def walk(self, gait: Gait) -> None: ...\n" if sys.version_info >= (3, 14) else "")
    )  # fmt: skip
    monkeypatch.syspath_prepend(tmp_path)
    manager = Registry(["lazy_manager"]).managers["lazy_manager.LazyManager"]
    assert list(manager.conditions) == ["when_fast", "when_moving", "when_stopped"]


def test_every_reference_param_knows_what_it_refers_to(registry):
    """Hints the library only imports for type checking must still give a $ref kind."""
    functions = registry.functions
    imu = functions["observations.read_imu"].params["imu"]
    assert ref_kinds(imu.annotation) == {"IMUSensor"}
    params = functions["rewards.command_tracking_lin_vel"].params
    assert ref_kinds(params["entity_manager"].annotation) == {"EntityManager"}
    assert ref_kinds(params["entity"].annotation) == {"RigidEntity"}
    layout = registry.managers["TerrainManager"].params["layout"]
    assert ref_kinds(layout.annotation) == {"TerrainLayout"}


def test_the_catalog_has_the_defaults_a_spec_gets(registry):
    catalog = json.loads(json.dumps(registry.to_dict(), allow_nan=False))
    defaults = catalog["defaults"]
    # A spec that sets nothing gets the same values
    robot = {"file": "robot.urdf"}
    minimal = Spec.from_dict(
        {"schema_version": 1, "name": "tiny", "scene": {"robot": robot}}
    ).to_dict()
    assert defaults["env"] == minimal["env"]
    assert defaults["camera"] == minimal["scene"]["camera"]
    assert defaults["training"] == minimal["training"]
    # to_dict leaves out empty options, a plane's grid, and an object's null position
    assert defaults["terrain"] == {"type": "plane", "grid": [], "options": {}}
    assert {**robot, **defaults["robot"]} == {
        **minimal["scene"]["robot"],
        "options": {},
    }
    # The file is required, so it has no default
    assert "file" not in defaults["robot"]
    for shape in catalog["object_shapes"]:
        written = ObjectSpec.from_dict({"shape": shape["name"]}, "object").to_dict()
        assert set(shape["sizes"]) < set(written)
        written.pop("shape")
        assert written.items() <= defaults["object"].items()
    assert defaults["object"]["shape"] == "Box"
    assert defaults["object"]["pos"] is None
    assert defaults["object"]["colors"] == []


def test_registry_reads_genesis_options(registry):
    options = json.loads(json.dumps(registry.to_dict()))["options"]
    rigid = options["rigid"]["params"]
    # Enums by member name, as a spec writes them
    assert rigid["constraint_solver"]["schema"] == {"enum": ["CG", "Newton"]}
    assert rigid["constraint_solver"]["default"] == "Newton"
    # Described from the docstring, without the default it states
    assert rigid["enable_collision"]["doc"] == "Whether to enable collision detection."
    # dt is the env's
    assert "dt" not in rigid and "dt" not in options["sim"]["params"]


def test_registry_reads_robot_morph_options(registry):
    # allow_nan=False, as the studio's server sends it: JSON has no infinity
    morphs = json.loads(json.dumps(registry.to_dict(), allow_nan=False))["morphs"]
    urdf = morphs["URDF"]["params"]
    assert urdf["links_to_keep"]["schema"] == {
        "type": "array",
        "items": {"type": "string"},
    }
    assert urdf["merge_fixed_links"]["doc"]
    # An infinite default is left out, rather than given as null
    assert "default" not in urdf["decompose_robot_error_threshold"]
    assert not urdf["decompose_robot_error_threshold"]["required"]
    # The spec's robot sets its file and pose itself
    for name in ("file", "pos", "quat", "euler"):
        assert name not in urdf and name not in morphs["MJCF"]["params"]
    assert "links_to_keep" not in morphs["MJCF"]["params"]


def test_registry_reads_function_tags(registry):
    functions = registry.to_dict()["functions"]
    assert functions["rewards.dof_similar_to_default"]["tags"] == ["posture", "joints"]
    # Every built-in function has some, to be found by in the studio
    assert all(f.get("tags") for f in functions.values())
    # Last in the docstring, they stay out of the summary
    assert "Tags" not in functions["rewards.is_alive"]["doc"]


def test_registry_reads_parameter_docs(registry):
    params = registry.functions["observations.entity_dofs_position"].params
    # A description that runs on to the next line is read whole
    assert params["actuator_manager"].doc == (
        "The actuator manager for the robot/entity. "
        "This bypasses the need for dofs_idx and entity parameters."
    )
    # A manager documents its arguments too
    assert registry.managers["RewardManager"].params["cfg"].doc
    # Every built-in function and manager says what each of its params is for
    undocumented = [
        f"{name}.{param}"
        for entries in (registry.functions, registry.managers)
        for name, info in entries.items()
        for param, p in info.params.items()
        if not p.doc
    ]
    assert undocumented == []


def test_registry_reads_genesis_sensors(registry):
    catalog = json.loads(json.dumps(registry.to_dict(), allow_nan=False))
    sensors, patterns = catalog["sensors"], catalog["patterns"]
    # The concrete sensors that attach to a link, not the generic mixins they're built from
    assert {"IMU", "Raycaster", "Contact"} <= set(sensors)
    assert not any("Mixin" in name for name in sensors)
    # A ray-casting sensor takes the patterns its options' type allows
    assert "GridPattern" in sensors["Raycaster"]["patterns"]
    assert sensors["DepthCamera"]["patterns"] == ["DepthCameraPattern"]
    assert "patterns" not in sensors["IMU"]
    # Its link, offset and pattern are the spec's own fields, not options
    assert not {"link_idx_local", "pos_offset", "euler_offset", "pattern"} & set(
        sensors["Raycaster"]["params"]
    )
    # Options documented on the base classes they come from are described too
    assert sensors["Raycaster"]["params"]["noise"]["doc"]
    # Patterns take their arguments in an __init__ of their own
    grid = patterns["GridPattern"]["params"]
    assert grid["resolution"]["default"] == 0.1
    assert grid["resolution"]["doc"] == "Grid spacing in meters."


def test_registry_is_json(registry):
    # Strictly: a browser can't read the infinity Python writes by default
    catalog = json.loads(json.dumps(registry.to_dict(), allow_nan=False))
    cfg = catalog["managers"]["RewardManager"]["params"]["cfg"]["schema"]
    item = cfg["additionalProperties"]
    assert item["properties"]["fn"] == {"x-fn": "reward"}
    # NotRequired keys, written as strings under `from __future__ import annotations`
    assert item["required"] == ["fn", "weight"]
    assert "env" not in catalog["managers"]["RewardManager"]["params"]


def test_imports_add_your_own_functions():
    registry = Registry([__name__])
    info = registry.function(f"{__name__}.custom_reward")
    assert info.category == "any"
    assert info.params["scale"].default == 1.0


def test_unknown_import_is_an_error():
    with pytest.raises(SpecError, match="couldn't import"):
        Registry(["not_a_real_module_anywhere"])


@pytest.mark.parametrize("module", ["rewards", "events.mine"])
def test_an_import_cant_be_named_like_a_built_in_module(module):
    with pytest.raises(SpecError, match="built-in MDP module") as raised:
        Registry([module])
    assert raised.value.where == "imports"


"""
Validation
"""


def test_basic_spec_is_valid(basic, registry):
    assert errors_for(basic, registry) == []


def test_validation_lists_every_problem(basic, registry):
    managers = basic["managers"]
    managers[5]["class"] = "NopeManager"
    managers[2]["args"]["actuator_manager"] = {"$ref": "events"}
    managers[3]["args"]["cfg"]["height_target"]["fn"]["args"]["bogus"] = 1
    managers[3]["args"]["cfg"]["action_rate"]["fn"]["$fn"] = "rewards.nope"
    managers[4]["args"]["term_cfg"]["fall_over"]["fn"]["args"]["entity"] = {
        "$ref": "missing"
    }
    errors = errors_for(basic, registry)
    assert len(errors) == 5
    assert any(
        "(observation_manager): unknown manager class 'NopeManager'" in e
        for e in errors
    )
    assert any("expected ActuatorManager" in e for e in errors)
    assert any("unknown argument 'bogus'" in e for e in errors)
    assert any("unknown MDP function 'rewards.nope'" in e for e in errors)
    assert any("'missing', which isn't in the spec" in e for e in errors)


def test_required_params_are_checked(basic, registry):
    basic["managers"].append(
        {
            "id": "imu_obs",
            "class": "ObservationManager",
            "args": {
                "name": "imu",
                "cfg": {
                    "imu": {"fn": {"$fn": "observations.read_imu"}},
                },
            },
        }
    )
    assert any("'imu' is required" in e for e in errors_for(basic, registry))


def test_sensors_can_be_referred_to(basic, registry):
    basic["scene"]["sensors"] = {"imu": {"type": "IMU", "link": "base"}}
    basic["managers"].append(
        {
            "id": "imu_obs",
            "class": "ObservationManager",
            "args": {
                "name": "imu",
                "cfg": {
                    "imu": {
                        "fn": {
                            "$fn": "observations.read_imu",
                            "args": {"imu": {"$ref": "sensors.imu"}},
                        }
                    },
                },
            },
        }
    )
    assert errors_for(basic, registry) == []
    basic["scene"]["sensors"]["imu"]["type"] = "Raycaster"
    assert any("expected IMUSensor" in e for e in errors_for(basic, registry))


def test_only_one_reward_manager(basic, registry):
    extra = copy.deepcopy(basic["managers"][3])
    extra["id"] = "more_rewards"
    basic["managers"].append(extra)
    assert any("only one reward manager" in e for e in errors_for(basic, registry))


def test_duration_events_need_a_duration(basic, registry):
    push = {"$fn": "events.push_force", "args": {"force": [10, 40]}}
    kick = {"$fn": "events.push_velocity", "args": {}}
    events = basic["managers"][0]["args"]
    events["on_interval"] = {
        "shove": {"fn": push, "interval_range_s": [4, 8]},
        "kick": {"fn": kick, "duration_range_s": 0.2},
    }
    errors = errors_for(basic, registry)
    assert any("needs a 'duration_range_s'" in e for e in errors)
    assert any("only for duration events" in e for e in errors)


def test_only_interval_events_can_last(basic, registry):
    push = {"$fn": "events.push_force", "args": {"force": [10, 40]}}
    basic["managers"][0]["args"]["on_reset"]["shove"] = {
        "fn": push,
        "duration_range_s": 0.2,
    }
    errors = errors_for(basic, registry)
    assert any("only runs on an interval" in e for e in errors)


@pytest.mark.parametrize("grid", [[["Flat", "Flat"], ["Flat"]], [["Flat"], []]])
def test_terrain_rows_need_the_same_length(grid, basic, registry):
    cells = [[{"type": name} for name in row] for row in grid]
    basic["scene"]["terrain"] = {"type": "layout", "grid": cells}
    problems = errors_for(basic, registry)
    assert any("same number of subterrains" in problem for problem in problems)


def test_terrain_cells_are_checked(basic, registry):
    basic["scene"]["terrain"] = {
        "type": "layout",
        "grid": [[{"type": "Flat"}, {"type": "Lava"}]],
    }
    assert any("unknown subterrain 'Lava'" in e for e in errors_for(basic, registry))


@pytest.mark.parametrize(
    "path, value, where",
    [
        ((), {"manager": []}, "spec"),
        (("scene",), {"sensor": {}}, "scene"),
        (("scene", "robot"), {"position": [0, 0, 1]}, "scene.robot"),
        (("scene", "rigid"), {"dt": 0.01}, "scene.rigid"),
        (("training",), {"num_env": 64}, "training"),
        (("training",), {"num_envs": 0}, "training.num_envs"),
        (("training", "cfg"), {"num_steps_per_env": "24"}, "training.cfg.num_steps"),
    ],
)
def test_a_key_that_means_nothing_is_refused(basic, path, value, where):
    section = basic
    for key in path:
        section = section.setdefault(key, {})
    section.update(value)
    with pytest.raises(SpecError) as raised:
        Spec.from_dict(basic)
    assert raised.value.where.startswith(where)


@pytest.mark.parametrize(
    "sensor, problem",
    [
        ({"type": "Radar"}, "unknown sensor type 'Radar'"),
        ({"type": "IMU", "options": {"nois": 1}}, "unknown option 'nois'"),
        (
            {"type": "Raycaster", "options": {"pattern": {"type": "Spiral"}}},
            "unknown pattern 'Spiral'",
        ),
        (
            {
                "type": "Raycaster",
                "options": {"pattern": {"type": "GridPattern", "step": 1}},
            },
            "unknown argument 'step'",
        ),
        ({"type": "IMU", "options": {"pattern": {}}}, "takes no pattern"),
    ],
)
def test_sensors_are_checked(basic, registry, sensor, problem):
    basic["scene"]["sensors"] = {"eye": sensor}
    problems = errors_for(basic, registry)
    assert any(problem in e and "scene.sensors.eye" in e for e in problems)


def test_genesis_options_are_checked(basic, registry):
    basic["scene"]["sim"] = {"substep": 2}
    basic["scene"]["rigid"] = {"constraint_solver": "Newtn"}
    basic["scene"]["robot"]["options"] = {"scael": 2}
    problems = errors_for(basic, registry)
    assert any("scene.sim: unknown option 'substep'" in e for e in problems)
    assert any("Newton" in e and "'Newtn'" in e for e in problems)
    assert any("unknown option 'scael'" in e for e in problems)


@pytest.mark.parametrize(
    "value",
    [
        {"$ref": ["robot"]},
        {"$fn": {"name": "rewards.is_alive"}},
        {"$fn": "rewards.is_alive", "args": [1]},
        {"$obj": 3},
        {"$code": "name_with_no_module"},
        {},
    ],
)
def test_a_malformed_function_is_a_problem(basic, registry, value):
    rewards_manager = next(
        m for m in basic["managers"] if m["class"] == "RewardManager"
    )
    item = {"weight": 1.0, "fn": value} if value else {"weight": 1.0}
    rewards_manager["args"]["cfg"] = {"broken": item}
    assert any("broken" in e for e in errors_for(basic, registry))


def test_a_manager_cant_refer_to_itself(basic, registry):
    actuators = basic["managers"][1]
    actuators["args"]["entity"] = {"$ref": actuators["id"]}
    assert any("refer to itself" in e for e in errors_for(basic, registry))


@pytest.mark.parametrize(
    "when, message",
    [
        ({"$ref": "attitude.when_gone"}, "isn't in the spec"),
        ({"$ref": "attitude.build"}, "isn't in the spec"),
        ({"$ref": "attitude.when_level", "args": {"angle": 1}}, "unknown argument 'angle'"),
        ({"$ref": "attitude.when_level", "args": [1]}, "'args' must be an object"),
        ({"$ref": "attitude"}, "can't be used here"),
        ({"$fn": "attitude.when_level"}, "use '$ref' instead"),
        ({"$ref": "robot", "args": {}}, "takes no 'args'"),
    ],
)  # fmt: skip
def test_a_managers_condition_is_checked(everything, registry, when, message):
    rewards = next(m for m in everything["managers"] if m["class"] == "RewardManager")
    rewards["args"]["cfg"]["stand_still"]["when"] = when
    problems = errors_for(everything, registry)
    assert any(".stand_still.when" in p and message in p for p in problems), problems


def test_a_reference_in_a_conditions_arguments_counts():
    when = {"$ref": "attitude.when_near", "args": {"target": {"$ref": "beacon"}}}
    assert list(iter_refs({"when": when})) == ["attitude.when_near", "beacon"]


def test_a_condition_goes_only_in_when(everything, registry):
    """A curriculum's ``when`` has one answer for all the environments, not one for each."""
    level = {"$ref": "attitude.when_level"}
    curriculum = next(m for m in everything["managers"] if m["id"] == "curriculum")
    curriculum["args"]["cfg"]["clear_the_goal"]["when"] = level
    rewards = next(m for m in everything["managers"] if m["class"] == "RewardManager")
    rewards["args"]["cfg"]["stand_still"]["fn"] = level
    problems = errors_for(everything, registry)
    explained = [p for p in problems if "'when' of a reward or termination" in p]
    assert len(explained) == 2, problems


"""
Ordering
"""


def test_managers_are_built_after_what_they_refer_to(basic):
    # Move the action manager first; it refers to the actuator manager
    basic["managers"].insert(0, basic["managers"].pop(2))
    order = manager_order(Spec.from_dict(basic))
    assert order.index("action_manager") > order.index("actuator_manager")


def test_a_reference_cycle_is_an_error(basic, registry):
    basic["managers"][1]["args"]["entity"] = {"$ref": "action_manager"}
    with pytest.raises(SpecError, match="cycle"):
        manager_order(Spec.from_dict(basic))
    assert any("cycle" in e for e in errors_for(basic, registry))


"""
Decoding
"""


def test_resolver_builds_functions_and_values(registry):
    robot = object()
    resolver = Resolver(registry, {"robot": robot}, num_envs=3)

    fn = resolver.decode(
        {
            "$fn": "reset.position",
            "args": {"position": [0, 0, 0.4], "quat": [1, 0, 0, 0]},
        },
        None,
        "x",
    )
    assert isinstance(fn, reset.position)
    # JSON lists become the tuples the field is typed as
    assert fn.position == (0, 0, 0.4)
    assert fn.quat == (1, 0, 0, 0)
    # Whole numbers, as JavaScript writes 1.0, are floats where floats are expected, so
    # the tensors made from them are float tensors
    assert all(type(v) is float for v in fn.quat)

    tracking = resolver.decode(
        {
            "$fn": "rewards.command_tracking_lin_vel",
            "args": {
                "command": {"$tensor": [0.5, 0.0], "per_env": True},
                "entity": {"$ref": "robot"},
            },
        },
        None,
        "x",
    )
    assert isinstance(tracking, rewards.command_tracking_lin_vel)
    assert tracking.entity is robot
    assert tracking.command.shape == (3, 2)

    noisy = resolver.decode(
        {"$obj": "NoisyValue", "args": {"value": 20, "noise": 2}}, None, "x"
    )
    assert isinstance(noisy, NoisyValue)


def test_resolver_keeps_lists_that_are_lists(registry):
    info = registry.managers["ActuatorManager"]
    resolver = Resolver(registry, {}, num_envs=1)
    args = resolver.args({"joint_names": [".*_hip", ".*_calf"]}, info.params, "x")
    assert args["joint_names"] == [".*_hip", ".*_calf"]


def test_resolver_shapes_config_dicts(registry):
    info = registry.managers["EventManager"]
    resolver = Resolver(registry, {}, num_envs=1)
    args = resolver.args(
        {
            "on_interval": {
                "shove": {"fn": {"$code": "builtins:print"}, "interval_range_s": [4, 8]}
            }
        },
        info.params,
        "x",
    )
    assert args["on_interval"]["shove"]["interval_range_s"] == (4, 8)
    assert args["on_interval"]["shove"]["fn"] is print


def test_code_must_import(registry):
    resolver = Resolver(registry, {}, num_envs=1)
    with pytest.raises(SpecError, match="couldn't import"):
        resolver.decode({"$code": "nowhere.at_all:thing"}, None, "x")


def test_a_sensor_on_a_site_has_no_placement_of_its_own(basic):
    basic["scene"]["sensors"] = {"imu": {"type": "IMU", "site": "imu"}}
    # The site is its link and offsets, so none are written
    assert Spec.from_dict(basic).to_dict()["scene"]["sensors"]["imu"] == {
        "type": "IMU",
        "site": "imu",
    }

    basic["scene"]["sensors"]["imu"]["link"] = "base"
    with pytest.raises(SpecError, match="placement from the site") as raised:
        Spec.from_dict(basic)
    assert raised.value.where == "scene.sensors.imu"


def test_objects_write_only_the_sizes_of_their_shape(basic):
    basic["scene"]["objects"] = {
        "goal": {"shape": "Cylinder", "radius": 0.1, "height": 0.4},
    }
    assert Spec.from_dict(basic).to_dict()["scene"]["objects"]["goal"] == {
        "shape": "Cylinder",
        "radius": 0.1,
        "height": 0.4,
        "count": 1,
        "fixed": False,
    }
    # Rests on the ground, a metre in front of the robot
    assert Spec.from_dict(basic).scene.objects["goal"].start(0) == (1.0, 0.0, 0.2)

    basic["scene"]["objects"]["goal"]["size"] = [1, 1, 1]
    with pytest.raises(SpecError, match="unknown option") as raised:
        Spec.from_dict(basic)
    assert raised.value.where == "scene.objects.goal"


@pytest.mark.parametrize(
    "obj, where",
    [
        ({"shape": "Cone"}, "scene.objects.rocks"),
        ({"count": 0}, "scene.objects.rocks.count"),
        ({"size": [0.1, 0, 0.1]}, "scene.objects.rocks.size"),
        ({"colors": [[1, 0]]}, "scene.objects.rocks.colors[0]"),
    ],
)
def test_objects_that_cant_be_built(basic, obj, where):
    basic["scene"]["objects"] = {"rocks": obj}
    with pytest.raises(SpecError) as raised:
        Spec.from_dict(basic)
    assert raised.value.where == where


def test_a_group_of_objects_goes_where_a_list_does(basic, registry):
    basic["scene"]["objects"] = {"rocks": {"count": 5}, "goal": {}}
    events = next(m for m in basic["managers"] if m["class"] == "EventManager")
    # An event runs once per object of a group
    events["args"]["on_reset"]["rocks"] = {
        "fn": {
            "$fn": "reset.randomize_annulus_position",
            "args": {"entity": {"$ref": "objects.rocks"}, "radius_range": [1, 2]},
        }
    }
    rewards_ = next(m for m in basic["managers"] if m["class"] == "RewardManager")
    rewards_["args"]["cfg"]["clear"] = {
        "weight": -1.0,
        "fn": {
            "$fn": "rewards.keep_clear",
            "args": {"entities": {"$ref": "objects.rocks"}, "clearance": 0.3},
        },
    }
    # ...and a group of one is the one object
    rewards_["args"]["cfg"]["height"] = {
        "weight": -1.0,
        "fn": {
            "$fn": "rewards.base_height",
            "args": {"target_height": 0.3, "entity": {"$ref": "objects.goal"}},
        },
    }
    assert errors_for(basic, registry) == []

    # But a group of many isn't one object anywhere else
    rewards_["args"]["cfg"]["height"]["fn"]["args"]["entity"] = {
        "$ref": "objects.rocks"
    }
    assert errors_for(basic, registry) == [
        "managers[3] (reward_manager).cfg.height.fn.args.entity: 'objects.rocks' is 5 "
        "objects, and this takes one. Only an event's entity can be a group, which runs "
        "the event once for each object."
    ]
