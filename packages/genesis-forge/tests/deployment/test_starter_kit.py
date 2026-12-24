"""The robot starter kit: its files, and whether its program runs with only sensors filled in."""

import importlib.util
import sys
import zipfile
from types import SimpleNamespace

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator

from genesis_forge.deployment import (
    ExportError,
    export,
    unmeasured_observations,
    write_starter_kit,
)
from genesis_forge.managers import (
    CommandManager,
    TorqueActionManager,
    VelocityActionManager,
)
from genesis_forge.mdp import observations

NUM_ACTIONS = 3


class InferenceSession:
    """onnxruntime's session, which the tests don't install, on top of ONNX's own evaluator."""

    def __init__(self, path, providers):
        self.evaluator = ReferenceEvaluator(path)

    def get_inputs(self):
        return [
            SimpleNamespace(
                name=value.name,
                shape=[size.dim_value for size in value.type.tensor_type.shape.dim],
            )
            for value in self.evaluator.proto_.graph.input
        ]

    def run(self, output_names, inputs):
        return self.evaluator.run(output_names, inputs)


def write_policy(path, num_observations, recurrent=False):
    """
    A policy whose actions are all 0.5. A recurrent one adds its memory, which counts the steps.
    """

    def tensor(name, shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    weights = helper.make_tensor(
        "weights",
        TensorProto.FLOAT,
        [num_observations, NUM_ACTIONS],
        np.zeros(num_observations * NUM_ACTIONS),
    )
    half = helper.make_tensor("half", TensorProto.FLOAT, [1], [0.5])
    one = helper.make_tensor("one", TensorProto.FLOAT, [1], [1.0])
    inputs = [tensor("obs", [1, num_observations])]
    outputs = [tensor("actions", [1, NUM_ACTIONS])]
    nodes = [helper.make_node("MatMul", ["obs", "weights"], ["zeros"])]
    if recurrent:
        inputs.append(tensor("h_in", [1, 1]))
        outputs.append(tensor("h_out", [1, 1]))
        nodes.append(helper.make_node("Add", ["zeros", "half"], ["halves"]))
        nodes.append(helper.make_node("Add", ["halves", "h_in"], ["actions"]))
        nodes.append(helper.make_node("Add", ["h_in", "one"], ["h_out"]))
    else:
        nodes.append(helper.make_node("Add", ["zeros", "half"], ["actions"]))
    graph = helper.make_graph(nodes, "policy", inputs, outputs, [weights, half, one])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 10
    onnx.save(model, str(path))
    return path


@pytest.fixture
def make_kit(tmp_path):
    """Export an environment, write its kit, and unzip it. Returns the kit's folder."""

    def _make(env, recurrent=False):
        size = env.observation_manager.observation_space.shape[0]
        policy = write_policy(tmp_path / "policy.onnx", size, recurrent)
        bundle = export(env, tmp_path / "walk.gfb", policy_path=policy, verbose=False)
        kit = write_starter_kit(env, bundle, tmp_path / "walk.zip")
        with zipfile.ZipFile(kit) as archive:
            archive.extractall(tmp_path / "unzipped")
        return tmp_path / "unzipped" / "walk"

    return _make


@pytest.fixture
def load_program(monkeypatch):
    """Import a kit's run.py, with the stand-in for onnxruntime."""
    fake = SimpleNamespace(InferenceSession=InferenceSession)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)

    def _load(kit):
        spec = importlib.util.spec_from_file_location("kit_run", kit / "run.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return _load


@pytest.fixture
def walking_cfg():
    return {
        "gyro": {
            "fn": lambda env: torch.ones((env.num_envs, 3)) * 0.5,
            "description": "Body-frame angular velocity",
            "units": "rad/s",
        },
        "last_actions": {"fn": observations.current_actions()},
    }


def run_for(program, num_steps, readings):
    """Run the kit's loop for a few steps. Returns the targets sent, and when it stopped."""
    sent = []
    events = []

    def read_sensors():
        if len(sent) == num_steps:
            raise KeyboardInterrupt
        return dict(readings)

    def send_to_motors(targets):
        sent.append(targets)
        events.append("send")

    program.read_sensors = read_sensors
    program.send_to_motors = send_to_motors
    program.stop_motors = lambda: events.append("stop")
    program.run(program.load_bundle(program.BUNDLE_FILE))
    return sent, events


def test_the_kit_has_everything_the_robot_needs(make_env, make_kit):
    kit = make_kit(make_env())
    assert sorted(path.name for path in kit.iterdir()) == [
        "README.md",
        "requirements.txt",
        "run.py",
        "walk.gfb",
    ]
    requirements = (kit / "requirements.txt").read_text()
    assert "genesis-forge-runtime" in requirements
    assert "onnxruntime" in requirements


def test_the_program_never_needs_genesis_forge(make_env, make_kit):
    program = (make_kit(make_env()) / "run.py").read_text()
    imports = [line for line in program.splitlines() if " import " in f" {line}"]
    assert not any("genesis_forge " in line or "torch" in line for line in imports)


def test_no_placeholder_is_left_in(make_env, make_kit, walking_cfg):
    kit = make_kit(make_env(cfg=walking_cfg))
    for name in ("run.py", "README.md", "requirements.txt"):
        assert "$" not in (kit / name).read_text()


def test_the_loop_runs_the_policy_and_stops_the_motors(
    make_env, make_kit, load_program, walking_cfg
):
    program = load_program(make_kit(make_env(cfg=walking_cfg, dt=0.001)))
    sent, events = run_for(program, 3, {"gyro": [0.1, 0.2, 0.3]})
    # The default pose, plus the policy's 0.5 at a scale of 0.5
    assert sent[0] == pytest.approx({"FL_hip": 0.35, "FL_knee": 0.45, "FR_hip": 0.55})
    assert events == ["stop", "send", "send", "send", "stop"]


def test_the_loop_keeps_the_rate_the_policy_was_trained_at(
    make_env, make_kit, load_program, walking_cfg, monkeypatch
):
    program = load_program(make_kit(make_env(cfg=walking_cfg, dt=0.02)))
    now = 0.0
    slept = []

    def sleep(seconds):
        nonlocal now
        now += seconds
        slept.append(seconds)

    clock = SimpleNamespace(monotonic=lambda: now, sleep=sleep)
    monkeypatch.setattr(program, "time", clock)
    run_for(program, 4, {"gyro": [0.1, 0.2, 0.3]})
    # Every step waits, not only the first
    assert slept == pytest.approx([0.02] * 4)


def test_the_policy_gets_its_own_last_actions(
    make_env, make_kit, load_program, walking_cfg, monkeypatch
):
    program = load_program(make_kit(make_env(cfg=walking_cfg, dt=0.001)))
    seen = []
    run_policy = program.Policy.__call__

    def watched(policy, observation):
        seen.append(observation[3:].tolist())
        return run_policy(policy, observation)

    monkeypatch.setattr(program.Policy, "__call__", watched)
    run_for(program, 2, {"gyro": [0.1, 0.2, 0.3]})
    assert seen == [[0.0] * 3, [0.5] * 3]


def test_a_recurrent_policy_remembers(make_env, make_kit, load_program):
    kit = make_kit(make_env(dt=0.001), recurrent=True)
    program = load_program(kit)
    policy = program.Policy(program.load_bundle(program.BUNDLE_FILE))
    observation = np.zeros(6, dtype=np.float32)
    steps = [policy(observation)[0] for _ in range(3)]
    assert steps == [0.5, 1.5, 2.5]
    policy.reset()
    assert policy(observation)[0] == 0.5


def test_the_check_passes(make_env, make_kit, load_program, capsys):
    program = load_program(make_kit(make_env()))
    program.check(program.load_bundle(program.BUNDLE_FILE))
    output = capsys.readouterr().out
    assert "The joint targets match training" in output
    assert "The policy runs" in output


def test_nothing_moves_until_the_functions_are_written(
    make_env, make_kit, load_program, walking_cfg
):
    program = load_program(make_kit(make_env(cfg=walking_cfg)))
    bundle = program.load_bundle(program.BUNDLE_FILE)
    with pytest.raises(NotImplementedError, match="stop_motors"):
        program.run(bundle)

    # With the motors filled in, but the sensors still "..."
    sent = []
    program.stop_motors = lambda: None
    program.send_to_motors = sent.append
    with pytest.raises(Exception, match="gyro"):
        program.run(bundle)
    assert sent == []


def test_each_observation_is_described(make_env, make_kit, walking_cfg):
    walking_cfg["mystery"] = {"fn": lambda env: torch.zeros(env.num_envs, 2)}
    kit = make_kit(make_env(cfg=walking_cfg))
    program = (kit / "run.py").read_text()
    assert "# Body-frame angular velocity, in rad/s. 3 values." in program
    # Nothing says what this one is
    # There's a blank line before it, so it's clear which value each comment is for
    assert '\n\n        # 2 values.\n        "mystery": ...,' in program
    # The policy's own actions are filled in, so they aren't asked for
    assert '"last_actions": ...' not in program
    assert 'readings["last_actions"] = action_processor.last_raw_actions' in program


def test_a_command_says_what_its_values_are(make_env, make_kit):
    env = make_env()
    command = CommandManager(env, range={"forward": (-1, 1), "turn": (-2, 2)})
    cfg = {
        "by_function": {"fn": observations.command(command_manager=command)},
        "by_method": {"fn": command.observation},
    }
    program = (make_kit(make_env(cfg=cfg)) / "run.py").read_text()
    # Joined up again, since a long comment is wrapped
    comments = program.replace("\n        # ", " ")
    assert comments.count("In order: forward, turn.") == 2


def test_the_readme_has_the_gains(make_env, make_kit):
    readme = (make_kit(make_env()) / "README.md").read_text()
    # The columns line up as plain text
    assert "joint     default_pos   kp   kv" in readme
    assert "FL_knee   0.2           50   0.5" in readme
    assert "the same `kp` and `kv`, because" in readme
    assert "2. Slowly move the joints to the `default_pos`" in readme


@pytest.mark.parametrize(
    ("action_manager", "columns", "has_starting_pose"),
    [
        (VelocityActionManager, "joint     kv", False),
        (TorqueActionManager, "joint     default_pos", True),
    ],
)
def test_the_readme_only_has_the_settings_the_targets_use(
    make_env, make_kit, action_manager, columns, has_starting_pose
):
    env = make_env(action_manager=action_manager)
    readme = (make_kit(env) / "README.md").read_text()
    assert f"{columns}\n" in readme
    assert "`kp`" not in readme
    assert ("Slowly move the joints" in readme) == has_starting_pose
    no_gains = "there are no gains to set" in readme
    assert no_gains == (action_manager is TorqueActionManager)


def test_observations_without_a_sensor_are_pointed_out(
    make_env, make_kit, walking_cfg, monkeypatch
):
    velocity = observations.entity_linear_velocity
    monkeypatch.setattr(velocity, "build", lambda self: None)
    monkeypatch.setattr(
        velocity, "__call__", lambda self, env: torch.zeros(env.num_envs, 3)
    )
    walking_cfg["velocity"] = {"fn": velocity()}
    env = make_env(cfg=walking_cfg)
    assert list(unmeasured_observations(env)) == ["velocity"]
    readme = (make_kit(env) / "README.md").read_text()
    # Joined up again, since the README is wrapped
    assert (
        "`velocity` uses `observations.entity_linear_velocity`, which comes straight from the "
        "simulator. Most robots can't measure"
    ) in readme.replace("\n", " ")


def test_a_bundle_without_an_onnx_policy_is_refused(make_env, tmp_path):
    env = make_env()
    bundle = export(env, tmp_path / "walk.gfb", verbose=False)
    with pytest.raises(ExportError, match="no ONNX policy"):
        write_starter_kit(env, bundle, tmp_path / "walk.zip")


def test_a_bundle_folder_is_refused(make_env, tmp_path):
    env = make_env()
    policy = write_policy(tmp_path / "policy.onnx", 6)
    bundle = export(
        env, tmp_path / "walk", policy_path=policy, archive=False, verbose=False
    )
    with pytest.raises(ExportError, match=".gfb file"):
        write_starter_kit(env, bundle, tmp_path / "walk.zip")
