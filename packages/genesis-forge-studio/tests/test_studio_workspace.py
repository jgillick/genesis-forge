"""Finding experiments in a workspace, and adding specs to it."""

import json
from pathlib import Path

import pytest

from genesis_forge.spec import Registry, Spec, validate
from genesis_forge.spec.schema import TrainingSpec
from genesis_forge_studio.workspace import Workspace, spec_json


def test_finds_code_and_spec_experiments(workspace: Workspace):
    experiments = {e.id: e for e in workspace.experiments()}
    assert set(experiments) == {"code:walker", "spec:specs/go2.json"}

    code = experiments["code:walker"]
    assert code.kind == "code"
    assert code.unsupported is None
    # Read from train.py, underscores and all
    assert code.defaults == {"num_envs": 2048, "max_iterations": 300}

    spec = experiments["spec:specs/go2.json"]
    assert spec.name == "go2"
    assert spec.defaults == {"num_envs": 64, "max_iterations": 10}


def test_other_json_is_not_a_spec(workspace: Workspace):
    (workspace.root / "specs" / "notes.json").write_text('{"hello": "world"}')
    assert {e.id for e in workspace.experiments()} == {
        "code:walker",
        "spec:specs/go2.json",
    }


def test_train_py_without_the_studio_arguments_is_unsupported(workspace: Workspace):
    (workspace.root / "walker" / "train.py").write_text(
        'parser.add_argument("--timesteps")'
    )
    experiment = workspace.experiment("code:walker")
    assert "--num_envs" in experiment.unsupported
    assert "--max_iterations" in experiment.unsupported


def test_skips_logs_and_venvs(workspace: Workspace):
    hidden = workspace.root / "walker" / "logs" / "copy"
    hidden.mkdir(parents=True)
    (hidden / "environment.py").write_text("")
    (hidden / "train.py").write_text("")
    assert len(workspace.experiments()) == 2


def test_extra_roots_are_labelled_from_their_own_folder(
    tmp_path_factory: pytest.TempPathFactory, workspace: Workspace
):
    elsewhere = tmp_path_factory.mktemp("elsewhere")
    examples = elsewhere / "examples" / "hopper"
    examples.mkdir(parents=True)
    (examples / "environment.py").write_text("")
    (examples / "train.py").write_text("")
    with_examples = Workspace(workspace.root, [elsewhere / "examples"])
    assert "code:examples/hopper" in {e.id for e in with_examples.experiments()}


def test_a_blank_spec_has_empty_managers_and_no_actions(workspace: Workspace):
    experiment = workspace.create_spec("Go2 Walk")
    assert experiment.id == "spec:specs/Go2-Walk.json"
    spec = Spec.from_file(experiment.path)
    assert spec.name == "Go2 Walk"
    registry = Registry()
    types = {registry.manager(m.cls).type for m in spec.managers}
    # The actions are left for the studio to ask for. Resets put the robot back where the
    # scene places it.
    assert types == {"actuator", "event", "observation", "reward", "termination"}
    assert validate(spec, registry) == []
    assert spec.training.cfg["algorithm"]["class_name"] == "PPO"


def test_an_example_trains_as_it_is(workspace: Workspace):
    (example,) = workspace.examples()
    spec = Spec.from_file(workspace.starting_point(example["id"]))
    registry = Registry()
    types = {registry.manager(m.cls).type for m in spec.managers}
    assert {"action", "observation", "reward", "termination"} <= types
    assert validate(spec, registry) == []


def test_starting_points(workspace: Workspace):
    assert workspace.starting_point(None) == workspace.starting_point("blank")
    spec = workspace.root / "specs" / "go2.json"
    assert workspace.starting_point("spec:specs/go2.json") == spec
    for missing in ("example:nope", "code:walker", "spec:nope.json"):
        with pytest.raises(KeyError):
            workspace.starting_point(missing)


def test_a_new_spec_can_copy_another(workspace: Workspace):
    source = workspace.root / "specs" / "go2.json"
    experiment = workspace.create_spec("copy", source)
    data = json.loads(experiment.path.read_text())
    assert data["name"] == "copy"
    assert data["training"] == json.loads(source.read_text())["training"]


def test_a_new_spec_does_not_overwrite_another(workspace: Workspace):
    with pytest.raises(FileExistsError):
        workspace.create_spec("go2")


def test_specs_keep_short_lists_on_one_line():
    text = spec_json(
        {"pos": [0, 0, 0.4], "names": ["a,b", "c"], "rows": [[1, 2], [3]], "empty": []}
    )
    assert '"pos": [0, 0, 0.4]' in text
    # Commas inside strings are left as they were
    assert '"names": ["a,b", "c"]' in text
    assert '"empty": []' in text
    assert json.loads(text)["rows"] == [[1, 2], [3]]


def test_brackets_inside_a_string_are_saved_as_typed():
    data = {"joint_names": ["joint_[1e5]", "leg_[ab]{2}"], "name": "a [1,2] b"}
    assert json.loads(spec_json(data)) == data


def test_every_example_can_be_trained():
    examples = Path(__file__).parents[3] / "examples"
    found = [e for e in Workspace(examples).experiments() if e.kind == "code"]
    assert len(found) > 10
    # This one trains with a runner of its own, which takes other arguments
    assert [e.name for e in found if e.unsupported] == ["multi_agent_rl"]
    navigation = next(e for e in found if e.name == "wheeled_robot_navigation")
    assert navigation.defaults == {"num_envs": 2048, "max_iterations": 250}


@pytest.mark.parametrize("content", [b'{"name": ', b'{"name": "caf\xe9"}'])
def test_a_spec_that_cant_be_read_is_listed_with_why(
    workspace: Workspace, content: bytes
):
    (workspace.root / "specs" / "broken.json").write_bytes(content)
    experiments = {e.id: e for e in workspace.experiments()}
    assert "couldn't be read" in experiments["spec:specs/broken.json"].unsupported
    assert experiments["spec:specs/go2.json"].unsupported is None


def test_an_experiment_gets_a_default_for_what_it_leaves_out(tmp_path: Path):
    spec = tmp_path / "specs" / "walk.json"
    spec.parent.mkdir()
    spec.write_text('{"schema_version": 1, "scene": {}, "training": {"num_envs": 8}}')
    (experiment,) = Workspace(tmp_path).experiments()
    assert experiment.defaults == {
        "num_envs": 8,
        "max_iterations": TrainingSpec.max_iterations,
    }
