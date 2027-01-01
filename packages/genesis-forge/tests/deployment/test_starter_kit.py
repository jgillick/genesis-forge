"""The robot starter kit: its files, and whether its program runs with only sensors filled in."""

import ast
import importlib.util
import signal
import subprocess
import sys
import zipfile
from types import SimpleNamespace

import numpy as np
import onnx
import pytest
import torch
from conftest import FakeActuatorManager, FakeManagedEnv
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator
from rsl_rl.models import RNNModel
from tensordict import TensorDict

from genesis_forge.deployment import (
    ExportError,
    export,
    unmeasured_observations,
    write_starter_kit,
)
from genesis_forge.managers import (
    CommandManager,
    ObservationManager,
    PositionActionManager,
    TorqueActionManager,
    VelocityActionManager,
)
from genesis_forge.mdp import observations
from genesis_forge.training import rsl_rl

NUM_ACTIONS = 3

# Runs a kit in a process of its own, so a test can send it signals. Stopping its motors takes a
# moment, which a second signal could cut short.
SIGNALLED_PROGRAM = """
import importlib.util, sys, time, types
import numpy as np

sys.modules["onnxruntime"] = types.ModuleType("onnxruntime")
spec = importlib.util.spec_from_file_location("kit_run", sys.argv[1])
program = importlib.util.module_from_spec(spec)
spec.loader.exec_module(program)

def stop_motors():
    print("stopping motors")
    time.sleep(0.5)
    print("motors stopped")

program.Policy = lambda bundle: lambda observation: np.zeros(3)
program.read_sensors = lambda: {"gyro": [0.0, 0.0, 0.0]}
program.send_to_motors = lambda targets: print("moving")
program.stop_motors = stop_motors
program.run(program.load_bundle(program.BUNDLE_FILE))
"""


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
    # The program changes how its process handles these, and here that's the tests' own
    handlers = {
        number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)
    }
    if hasattr(signal, "SIGHUP"):
        handlers[signal.SIGHUP] = signal.getsignal(signal.SIGHUP)

    def _load(kit):
        spec = importlib.util.spec_from_file_location("kit_run", kit / "run.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    yield _load
    for number, handler in handlers.items():
        signal.signal(number, handler)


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


def make_two_manager_env(wheel="FR_hip"):
    """Legs that move to positions and a wheel that turns, which the policy observes."""
    env = FakeManagedEnv()
    env.actuator_manager = FakeActuatorManager()
    env.managers["actuator"].append(env.actuator_manager)
    env.legs = PositionActionManager(
        env, actuator_manager=env.actuator_manager, actuator_joints="FL_.*", scale=0.5
    )
    env.wheel = VelocityActionManager(
        env, actuator_manager=env.actuator_manager, actuator_joints=wheel, scale=0.5
    )
    cfg = {
        "wheel_action": {"fn": observations.current_actions(action_manager=env.wheel)}
    }
    env.observation_manager = ObservationManager(env, cfg=cfg)
    return env.build()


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
    program = ast.parse((make_kit(make_env()) / "run.py").read_text())
    modules = set()
    for node in ast.walk(program):
        if isinstance(node, ast.Import):
            modules |= {name.name.split(".")[0] for name in node.names}
        elif isinstance(node, ast.ImportFrom):
            modules.add(node.module.split(".")[0])
    assert "genesis_forge_runtime" in modules
    assert not modules & {"genesis_forge", "genesis", "torch"}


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


@pytest.mark.parametrize("rnn_type", ["lstm", "gru"])
def test_a_trained_memory_works_like_it_did_in_training(
    rnn_type, make_env, load_program, tmp_path
):
    observation_group = "policy"
    num_observations = 6
    torch.manual_seed(0)
    policy = RNNModel(
        obs=TensorDict(
            {observation_group: torch.zeros(1, num_observations)}, batch_size=[1]
        ),
        obs_groups={"actor": [observation_group]},
        obs_set="actor",
        output_dim=NUM_ACTIONS,
        hidden_dims=[8],
        rnn_type=rnn_type,
        rnn_hidden_dim=8,
        rnn_num_layers=2,
    ).eval()
    env = make_env()
    policy_file = rsl_rl._export_onnx(policy, tmp_path)
    weights = tmp_path.glob(f"{policy_file.name}.*")
    bundle = export(
        env, tmp_path / "walk.gfb", policy_path=[policy_file, *weights], verbose=False
    )
    kit = write_starter_kit(env, bundle, tmp_path / "walk.zip")
    with zipfile.ZipFile(kit) as archive:
        archive.extractall(tmp_path / "unzipped")
    program = load_program(tmp_path / "unzipped" / "walk")

    exported = program.Policy(program.load_bundle(program.BUNDLE_FILE))
    policy.reset()
    for observation in torch.randn(4, num_observations):
        trained = policy(
            TensorDict({observation_group: observation[None]}, batch_size=[1])
        )
        actions = exported(observation.numpy())
        assert actions == pytest.approx(trained[0].detach().numpy(), abs=1e-4)


def test_two_action_managers(make_kit, load_program):
    env = make_two_manager_env()
    kit = make_kit(env)
    text = (kit / "run.py").read_text()
    assert "For FL_hip, FL_knee, it's a position, in radians" in text
    assert "For FR_hip, it's a velocity, in radians per second" in text

    program = load_program(kit)
    seen = []
    run_policy = program.Policy.__call__
    program.Policy.__call__ = lambda policy, observation: (
        seen.append(observation.tolist()) or run_policy(policy, observation)
    )
    sent, _ = run_for(program, 2, {})
    assert set(sent[0]) == {"FL_hip", "FL_knee", "FR_hip"}
    # Only the second manager's one action is observed
    assert seen == [[0.0], [0.5]]


def test_the_readme_only_calls_a_setting_varied_for_the_joints_it_varied_for(make_kit):
    env = make_two_manager_env()
    settings = env.actuator_manager.get_deployment_values()
    legs = {**settings, "joint_names": ["FL_hip", "FL_knee"]}
    legs["values"] = {name: values[:2] for name, values in settings["values"].items()}
    wheel = {**settings, "joint_names": ["FR_hip"], "randomized": ["kv"]}
    wheel["values"] = {name: values[2:] for name, values in settings["values"].items()}
    env.actuator_manager.get_deployment_values = lambda: legs
    second = FakeActuatorManager()
    second.get_deployment_values = lambda: wheel
    env.managers["actuator"].append(second)

    readme = (make_kit(env) / "README.md").read_text().replace("\n", " ")
    assert readme.count("Training varied") == 1
    assert readme.index("Training varied") > readme.index("FR_hip")


def test_a_joint_name_cannot_break_the_program(make_kit, monkeypatch):
    name = 'wheel"""\\'
    fake_init = FakeActuatorManager.__init__

    def rename(self, *args, **kwargs):
        fake_init(self, *args, **kwargs)
        self.dofs = {"FL_hip": 100, "FL_knee": 101, name: 102}

    monkeypatch.setattr(FakeActuatorManager, "__init__", rename)
    kit = make_kit(make_two_manager_env(wheel="wheel.*"))
    program = ast.parse((kit / "run.py").read_text())
    functions = {
        node.name: node for node in program.body if isinstance(node, ast.FunctionDef)
    }
    assert name in ast.get_docstring(functions["send_to_motors"])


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
    events = []
    program.stop_motors = lambda: events.append("stop")
    program.send_to_motors = lambda targets: events.append("send")
    with pytest.raises(Exception, match="gyro"):
        program.run(bundle)
    # Once before the first step, and again because of the error
    assert events == ["stop", "stop"]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows can't send these signals")
@pytest.mark.parametrize("times", [1, 2])
@pytest.mark.parametrize("name", ["SIGINT", "SIGTERM", "SIGHUP"])
def test_every_way_to_stop_the_program_stops_the_motors(
    make_env, make_kit, walking_cfg, name, times
):
    kit = make_kit(make_env(cfg=walking_cfg, dt=0.001))
    process = subprocess.Popen(
        [sys.executable, "-u", "-c", SIGNALLED_PROGRAM, str(kit / "run.py")],
        stdout=subprocess.PIPE,
        text=True,
        # The tests may be running in the background, where a shell turns Ctrl-C off
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
    )

    def wait_for(expected):
        assert any(line.strip() == expected for line in process.stdout)

    try:
        wait_for("moving")
        process.send_signal(getattr(signal, name))
        wait_for("stopping motors")
        if times == 2:
            process.send_signal(getattr(signal, name))
        assert process.communicate(timeout=20)[0].strip() == "motors stopped"
        assert process.returncode == 0
    finally:
        process.kill()


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="Windows has no SIGHUP")
def test_a_program_kept_running_with_nohup_ignores_a_closed_terminal(
    make_env, make_kit, load_program
):
    program = load_program(make_kit(make_env()))
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    program.listen_for_stop_signals()
    assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
    assert signal.getsignal(signal.SIGTERM) is program.handle_stop_signal


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has the real signal")
def test_ctrl_break_stops_the_program_on_windows(
    make_env, make_kit, load_program, monkeypatch
):
    # Another signal stands in for the one that only Windows has
    stand_in = signal.SIGUSR1
    monkeypatch.setattr(signal, "SIGBREAK", stand_in, raising=False)
    program = load_program(make_kit(make_env()))
    before = signal.getsignal(stand_in)
    try:
        program.listen_for_stop_signals()
        assert signal.getsignal(stand_in) is program.handle_stop_signal
    finally:
        signal.signal(stand_in, before)


def test_a_bundle_that_moves_the_joints_differently_is_refused(
    make_env, make_kit, load_program, monkeypatch
):
    velocity_bundle = make_kit(make_env(action_manager=VelocityActionManager))
    other_bundle = (velocity_bundle / "walk.gfb").read_bytes()
    program = load_program(make_kit(make_env()))
    monkeypatch.setattr(sys, "argv", ["run.py", "--check"])
    program.main()

    program.BUNDLE_FILE.write_bytes(other_bundle)
    for arguments in (["run.py", "--check"], ["run.py"]):
        monkeypatch.setattr(sys, "argv", arguments)
        with pytest.raises(SystemExit, match="Export a new starter kit"):
            program.main()


def comments_of(kit):
    """run.py, with its wrapped comments joined up again."""
    return (kit / "run.py").read_text().replace("\n        # ", " ")


def test_the_settings_an_observation_was_trained_with_are_listed(make_env, make_kit):
    options = SimpleNamespace(max_range=4.0)
    reading = SimpleNamespace(distances=torch.ones(4, 5))
    sensor = SimpleNamespace(_options=options, read=lambda: reading)
    distance = observations.raycaster_distance
    cfg = {
        "nearest": {"fn": distance(sensor=sensor, reduce="min", normalize=True)},
        "every_ray": {"fn": distance(sensor=sensor)},
    }
    comments = comments_of(make_kit(make_env(cfg=cfg)))
    settings = 'Trained with reduce="min", normalize=True, max_range=4.0.'
    assert settings in comments
    assert comments.count("Trained with") == 1


def floating_robot(num_dofs):
    """A robot with a floating base, whose joints are in another order than JOINTS."""
    joints = [
        SimpleNamespace(name="base", dofs_idx_local=[0, 1, 2, 3, 4, 5]),
        SimpleNamespace(name="FR_hip", dofs_idx_local=[6]),
        SimpleNamespace(name="FL_hip", dofs_idx_local=[7]),
        # A fixed joint has no DOFs
        SimpleNamespace(name="camera", dofs_idx_local=[]),
        SimpleNamespace(name="FL_knee", dofs_idx_local=[8]),
    ]

    def get_dofs_position(dofs_idx=None):
        count = num_dofs if dofs_idx is None else len(dofs_idx)
        return torch.zeros(4, count)

    return SimpleNamespace(joints=joints, get_dofs_position=get_dofs_position)


@pytest.mark.parametrize(
    ("dofs_idx", "expected"),
    [
        (None, "in order: base (6 values), FR_hip, FL_hip, FL_knee."),
        ([8, 6], "in order: FL_knee, FR_hip."),
        ([7, 8, 6], "One value for each joint, in the order of JOINTS."),
    ],
)
def test_joints_read_from_the_robot_are_in_its_own_order(
    make_env, make_kit, dofs_idx, expected
):
    position = observations.entity_dofs_position(
        entity=floating_robot(num_dofs=9), dofs_idx=dofs_idx
    )
    env = make_env(cfg={"dof_position": {"fn": position}})
    assert expected in comments_of(make_kit(env))


def test_an_unknown_joint_order_is_pointed_out(make_env, make_kit):
    # It has more values than the robot's joints account for
    position = observations.entity_dofs_position(entity=floating_robot(num_dofs=12))
    env = make_env(cfg={"dof_position": {"fn": position}})
    assert "may not be the order of JOINTS" in comments_of(make_kit(env))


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
