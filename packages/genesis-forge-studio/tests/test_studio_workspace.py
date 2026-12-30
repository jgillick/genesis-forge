"""Finding experiments in a workspace, and adding specs to it."""

import errno
import json
import shutil
from pathlib import Path

import pytest

from genesis_forge.spec import Registry, Spec, validate
from genesis_forge.spec.schema import TrainingSpec
from genesis_forge_studio.robots import model_files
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


def test_every_example_trains_as_it_is(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
):
    examples = {example["id"]: example for example in workspace.examples()}
    # The ones that come with the studio, and one from this checkout, though the workspace isn't
    # in it
    assert {
        "example:go2-walking",
        "example:unitree-humanoid-walk",
        "example:puck",
        "example:wheeled_robot_navigation",
    } <= set(examples)
    assert "example:basic" not in examples
    for example_id in examples:
        path = workspace.starting_point(example_id)
        spec = Spec.from_file(path)
        with monkeypatch.context() as patch:
            patch.syspath_prepend(path.parent)
            registry = Registry(spec.imports)
            types = {registry.manager(m.cls).type for m in spec.managers}
            assert {"action", "observation", "reward", "termination"} <= types
            assert validate(spec, registry) == [], example_id


def test_a_copy_of_an_example_in_the_checkout_has_what_it_needs(workspace: Workspace):
    source = workspace.starting_point("example:wheeled_robot_navigation")
    copy = workspace.create_spec("rover", source)
    assert (copy.path.parent / robot_file(copy.path)).is_file()
    assert (copy.path.parent / "head_events.py").is_file()


@pytest.mark.parametrize(
    ("example", "robot"),
    [
        ("unitree-humanoid-walk", "../robots/unitree_g1/g1.xml"),
        ("puck", "../robots/puck/puck.xml"),
    ],
)
def test_an_example_brings_its_robot_into_the_workspace(
    workspace: Workspace, example: str, robot: str
):
    source = workspace.starting_point(f"example:{example}")
    copy = workspace.create_spec("mine", source)
    assert robot_file(copy.path) == robot
    assert len(model_files(copy.path.parent / robot)) > 5
    # Another spec uses the copy that's already there
    second = workspace.create_spec("second", source)
    assert robot_file(second.path) == robot


def test_a_robot_copy_that_was_cut_off_is_made_again(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
):
    def run_out_of_space(source, target, **options):
        (Path(target) / "puck.xml").write_text("half of it")
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(shutil, "copytree", run_out_of_space)
    with pytest.raises(OSError, match="No space"):
        workspace.copy_bundled_robot("puck")
    assert not list((workspace.root / "robots").iterdir())

    monkeypatch.undo()
    folder = workspace.copy_bundled_robot("puck")
    assert (folder / "puck.xml").is_file()
    assert [path.name for path in folder.parent.iterdir()] == ["puck"]


def test_an_example_that_cant_be_read_is_left_out(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
):
    broken = workspace.root / "broken.json"
    broken.write_text('{"name": ')
    monkeypatch.setattr(workspace, "_example_files", lambda: {"example:broken": broken})
    assert workspace.examples() == []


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


@pytest.fixture
def hopper(workspace: Workspace) -> Path:
    """A spec outside specs/, with a robot and a module of its own beside it."""
    folder = workspace.root / "hopper"
    (folder / "model").mkdir(parents=True)
    (folder / "model" / "hopper.xml").write_text("<mujoco/>")
    (folder / "hopper_rewards.py").write_text("import hopper_helpers\n")
    (folder / "hopper_helpers.py").write_text("SCALE = 2\n")
    (folder / "unrelated.py").write_text("")
    spec = {
        "schema_version": 1,
        "name": "hopper",
        "imports": ["hopper_rewards"],
        "scene": {"robot": {"morph": "MJCF", "file": "model/hopper.xml"}},
    }
    path = folder / "spec.json"
    path.write_text(json.dumps(spec))
    return path


def robot_file(spec_path: Path) -> str:
    return json.loads(spec_path.read_text())["scene"]["robot"]["file"]


def test_a_copy_in_another_folder_keeps_its_robot_and_modules(
    workspace: Workspace, hopper: Path
):
    specs = workspace.root / "specs"
    copy = workspace.create_spec("copy", hopper)
    assert robot_file(copy.path) == "../hopper/model/hopper.xml"
    assert (specs / robot_file(copy.path)).is_file()
    assert {path.name for path in specs.glob("*.py")} == {
        "hopper_rewards.py",
        "hopper_helpers.py",
    }
    # Another copy uses the modules that are already there
    workspace.create_spec("second", hopper)


def test_a_copy_does_not_replace_a_different_module(workspace: Workspace, hopper: Path):
    module = workspace.root / "specs" / "hopper_helpers.py"
    module.write_text("SCALE = 3\n")
    with pytest.raises(FileExistsError, match="hopper_helpers.py"):
        workspace.create_spec("copy", hopper)
    # Nothing is left half copied
    assert module.read_text() == "SCALE = 3\n"
    assert not (module.parent / "hopper_rewards.py").exists()
    assert not (module.parent / "copy.json").exists()


def test_a_copy_keeps_the_path_of_a_robot_that_comes_with_genesis(
    workspace: Workspace, hopper: Path
):
    data = json.loads(hopper.read_text())
    data["scene"]["robot"]["file"] = "urdf/go2/urdf/go2.urdf"
    hopper.write_text(json.dumps(data))
    copy = workspace.create_spec("copy", hopper)
    assert robot_file(copy.path) == "urdf/go2/urdf/go2.urdf"


def test_a_copy_brings_a_module_that_has_a_syntax_error(
    workspace: Workspace, hopper: Path
):
    (hopper.parent / "hopper_rewards.py").write_text("def broken(\n")
    workspace.create_spec("copy", hopper)
    assert (workspace.root / "specs" / "hopper_rewards.py").exists()


def test_a_copy_brings_a_package(workspace: Workspace, hopper: Path):
    (hopper.parent / "hopper_rewards.py").unlink()
    package = hopper.parent / "hopper_rewards"
    package.mkdir()
    (package / "__init__.py").write_text("SCALE = 2\n")
    workspace.create_spec("copy", hopper)
    copied = workspace.root / "specs" / "hopper_rewards" / "__init__.py"
    assert copied.read_text() == "SCALE = 2\n"
    workspace.create_spec("second", hopper)
    copied.write_text("SCALE = 3\n")
    with pytest.raises(FileExistsError, match="hopper_rewards"):
        workspace.create_spec("third", hopper)


def test_a_copy_does_not_mix_up_a_module_and_a_package(
    workspace: Workspace, hopper: Path
):
    folder = workspace.root / "specs" / "hopper_rewards"
    folder.mkdir()
    # Python imports the module before a folder without an __init__.py
    workspace.create_spec("copy", hopper)
    (folder / "__init__.py").write_text("")
    with pytest.raises(FileExistsError, match="hopper_rewards already exists"):
        workspace.create_spec("second", hopper)


def test_a_copied_package_does_not_hide_a_module(workspace: Workspace, hopper: Path):
    (hopper.parent / "hopper_helpers.py").unlink()
    package = hopper.parent / "hopper_helpers"
    package.mkdir()
    (package / "__init__.py").write_text("")
    module = workspace.root / "specs" / "hopper_helpers.py"
    module.write_text("SCALE = 2\n")
    with pytest.raises(FileExistsError, match="hopper_helpers.py already exists"):
        workspace.create_spec("copy", hopper)


def test_a_packages_data_is_part_of_it(workspace: Workspace, hopper: Path):
    package = hopper.parent / "hopper_helpers"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "gains.json").write_text("[1]")
    workspace.create_spec("copy", hopper)
    (package / "gains.json").write_text("[2]")
    with pytest.raises(FileExistsError, match="hopper_helpers"):
        workspace.create_spec("second", hopper)


@pytest.fixture
def outside(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A folder outside the workspace, with a file in it."""
    folder = tmp_path_factory.mktemp("outside")
    (folder / "secret.py").write_text("KEY = 1\n")
    return folder


@pytest.mark.parametrize("link", ["hopper_helpers.py", "copy.json"])
def test_a_copy_does_not_write_through_a_link(
    workspace: Workspace, hopper: Path, outside: Path, link: str
):
    (workspace.root / "specs" / link).symlink_to(outside / "created")
    with pytest.raises(FileExistsError, match=link):
        workspace.create_spec("copy", hopper)
    assert not (outside / "created").exists()


def test_a_copy_stays_in_the_workspace(
    workspace: Workspace, hopper: Path, outside: Path
):
    specs = workspace.root / "specs"
    specs.rename(workspace.root / "old_specs")
    specs.symlink_to(outside)
    for source in (hopper, None):
        with pytest.raises(PermissionError, match="outside the workspace"):
            workspace.create_spec("copy", source)
    assert [path.name for path in outside.iterdir()] == ["secret.py"]


def test_a_copy_does_not_bring_files_from_outside(
    workspace: Workspace, hopper: Path, outside: Path
):
    module = hopper.parent / "hopper_helpers.py"
    module.unlink()
    package = hopper.parent / "hopper_helpers"
    package.symlink_to(outside)
    with pytest.raises(PermissionError, match="link to outside"):
        workspace.create_spec("copy", hopper)
    package.unlink()
    package.mkdir()
    (package / "data").symlink_to(outside)
    with pytest.raises(PermissionError, match="has a link in it"):
        workspace.create_spec("copy", hopper)
    assert not (workspace.root / "specs" / "hopper_rewards.py").exists()


def test_a_spec_with_mistakes_can_be_copied(workspace: Workspace, hopper: Path):
    data = json.loads(hopper.read_text())
    manager = {"id": "m", "class": "RewardManager", "args": {"cfg": {"$code": 5}}}
    hopper.write_text(json.dumps({**data, "managers": [manager]}))
    workspace.create_spec("bad-code", hopper)
    hopper.write_text(json.dumps({**data, "managers": "none"}))
    workspace.create_spec("unreadable", hopper)
    assert (workspace.root / "specs" / "unreadable.json").exists()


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
