"""The builder's API: the catalog, reading and saving specs, and robot previews."""

import asyncio
import json
import os
import shutil
import sys
from pathlib import Path
from urllib.parse import quote

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from genesis_forge_studio import files
from genesis_forge_studio.preview import Previewer
from genesis_forge_studio.preview.default_pose import default_pose
from genesis_forge_studio.robots import model_files
from genesis_forge_studio.runs import Run
from genesis_forge_studio.server import create_app
from genesis_forge_studio.settings import Settings
from genesis_forge_studio.studio import Studio
from genesis_forge_studio.workspace import Workspace

SPEC_ID = "spec:specs/go2.json"


@pytest.fixture
def client(workspace: Workspace):
    with TestClient(create_app(workspace), base_url="http://localhost") as client:
        yield client


@pytest.fixture
def spec(client: TestClient) -> dict:
    return client.get("/api/spec", params={"experiment": SPEC_ID}).json()["spec"]


def save_spec(client: TestClient, spec: dict):
    """Save the spec over the version that's there now."""
    revision = client.get("/api/spec", params={"experiment": SPEC_ID}).json()[
        "revision"
    ]
    return client.put(
        "/api/spec", params={"experiment": SPEC_ID, "based_on": revision}, json=spec
    )


def test_a_spec_changed_since_it_was_opened_isnt_saved_over(
    client: TestClient, workspace: Workspace, spec: dict
):
    opened = client.get("/api/spec", params={"experiment": SPEC_ID}).json()
    assert save_spec(client, {**spec, "name": "newer"}).status_code == 200

    response = client.put(
        "/api/spec",
        params={"experiment": SPEC_ID, "based_on": opened["revision"]},
        json={**spec, "name": "older"},
    )
    assert response.status_code == 409
    saved = json.loads((workspace.root / "specs" / "go2.json").read_text())
    assert saved["name"] == "newer"


def test_a_page_that_shows_another_workspace_is_refused(
    client: TestClient, workspace: Workspace
):
    def status(shown: str) -> int:
        headers = {"x-studio-workspace": quote(shown)}
        params = {"experiment": SPEC_ID}
        return client.get("/api/spec", params=params, headers=headers).status_code

    assert status(str(workspace.root)) == 200
    assert status("/another/wörkspace") == 409


def test_the_catalog_lists_managers_with_their_bases(client: TestClient):
    registry = client.get("/api/registry").json()
    assert {"managers", "functions", "values", "subterrains"} <= set(registry)
    # What a $ref to an actuator manager can stand in for
    assert registry["managers"]["ActuatorManager"]["kinds"][0] == "ActuatorManager"
    assert "BaseManager" in registry["managers"]["ActuatorManager"]["kinds"]
    # What's on its way out is still there, for specs that use it, but said to be
    assert registry["managers"]["EntityManager"]["deprecated"]
    assert "deprecated" not in registry["managers"]["EventManager"]


def test_an_import_that_fails_is_reported(client: TestClient):
    response = client.get("/api/registry", params={"imports": "no_such_module"})
    assert response.status_code == 400
    assert "no_such_module" in response.json()["detail"]


def test_a_module_next_to_the_spec_can_be_imported(
    client: TestClient, workspace: Workspace
):
    # Where the spec's training runs, so where its own functions are written
    (workspace.root / "specs" / "studio_test_rewards.py").write_text(
        "from dataclasses import dataclass\n"
        "from genesis_forge.managers.config import MdpFn\n\n"
        "@dataclass(kw_only=True, eq=False)\n"
        "class upright(MdpFn):\n"
        '    """Reward for standing up."""\n'
        "    scale: float = 2.0\n\n"
        "    def __call__(self, env):\n"
        "        return env.robot.get_pos()[:, 2] * self.scale\n"
    )
    registry = client.get(
        "/api/registry",
        params={"experiment": SPEC_ID, "imports": "studio_test_rewards"},
    ).json()
    upright = registry["functions"]["studio_test_rewards.upright"]
    assert upright["doc"] == "Reward for standing up."
    assert upright["params"]["scale"]["default"] == 2.0


def test_problems_are_found_where_they_are(client: TestClient, spec: dict):
    spec["managers"] = [
        {
            "id": "actions",
            "class": "PositionActionManager",
            "args": {"actuator_manager": {"$ref": "nope"}},
        }
    ]
    errors = client.post("/api/spec/validate", json=spec).json()["errors"]
    assert {
        "message": "'$ref' to 'nope', which isn't in the spec",
        "where": "managers[0] (actions).actuator_manager",
    } in errors


def test_a_half_done_spec_is_saved_with_its_problems(
    client: TestClient, workspace: Workspace, spec: dict
):
    spec["managers"] = [{"id": "rewards", "class": "RewardManager", "args": {}}]
    response = save_spec(client, spec)
    assert response.status_code == 200
    assert response.json()["errors"] == [
        {"message": "'cfg' is required", "where": "managers[0] (rewards)"}
    ]
    saved = json.loads((workspace.root / "specs" / "go2.json").read_text())
    assert saved["managers"] == spec["managers"]


def test_a_spec_that_cant_be_read_is_not_saved(
    client: TestClient, workspace: Workspace
):
    before = (workspace.root / "specs" / "go2.json").read_text()
    response = save_spec(client, {"name": "x"})
    assert response.status_code == 400
    assert response.json()["detail"]["message"] == "'schema_version' is required"
    assert (workspace.root / "specs" / "go2.json").read_text() == before


def test_only_specs_can_be_edited(client: TestClient):
    response = client.get("/api/spec", params={"experiment": "code:walker"})
    assert response.status_code == 400


def test_new_specs_are_listed(client: TestClient):
    created = client.post(
        "/api/specs", json={"name": "fresh", "start_from": SPEC_ID}
    ).json()
    assert created["id"] == "spec:specs/fresh.json"
    ids = {e["id"] for e in client.get("/api/experiments").json()["experiments"]}
    assert "spec:specs/fresh.json" in ids
    assert client.post("/api/specs", json={"name": "fresh"}).status_code == 409
    missing = client.post(
        "/api/specs", json={"name": "x", "start_from": "example:nope"}
    )
    assert missing.status_code == 404


def delete_spec(client: TestClient, experiment: str = SPEC_ID, **params):
    return client.delete("/api/spec", params={"experiment": experiment, **params})


def test_a_deleted_spec_goes_to_the_trash(
    client: TestClient, workspace: Workspace, trash: Path
):
    module = workspace.root / "specs" / "my_rewards.py"
    module.write_text("")
    file = workspace.root / "specs" / "go2.json"
    text = file.read_text()

    assert delete_spec(client).json() == {"path": str(file)}
    assert (trash / "go2.json").read_text() == text
    assert module.exists()
    listed = client.get("/api/experiments").json()["experiments"]
    assert [experiment["id"] for experiment in listed] == ["code:walker"]
    assert delete_spec(client).status_code == 404


def test_a_spec_that_is_training_isnt_deleted(workspace: Workspace, trash: Path):
    # The app isn't started here, so the run waits in the queue
    client = TestClient(create_app(workspace), base_url="http://localhost")
    run = {
        "experiment_id": SPEC_ID,
        "num_envs": 1,
        "max_iterations": 1,
        "device": "cpu",
    }
    assert client.post("/api/runs", json=run).status_code == 200

    response = delete_spec(client)
    assert response.status_code == 409
    assert "Stop its run" in response.json()["detail"]
    assert not list(trash.iterdir())


def add_ended_run(workspace: Workspace, log_dir: Path) -> None:
    """Save a run of the spec, as if it had trained the last time the studio was open."""
    log_dir.mkdir(parents=True)
    (log_dir / "model_0.pt").write_text("")
    console_logs = workspace.state_dir / "logs"
    console_logs.mkdir(parents=True, exist_ok=True)
    (console_logs / "a-run.log").write_text("")
    run = Run(
        id="a-run",
        experiment_id=SPEC_ID,
        experiment_kind="spec",
        name="go2",
        log_dir=str(log_dir),
        num_envs=1,
        max_iterations=1,
        device="cpu",
        status="completed",
    )
    (workspace.state_dir / "runs.json").write_text(json.dumps([run.to_dict()]))


@pytest.mark.parametrize("with_runs", [False, True])
def test_a_specs_runs_are_only_deleted_when_asked(
    workspace: Workspace, trash: Path, with_runs: bool
):
    log_dir = workspace.state_dir / "runs" / "go2" / "a-run"
    add_ended_run(workspace, log_dir)
    client = TestClient(create_app(workspace), base_url="http://localhost")

    assert delete_spec(client, with_runs=with_runs).status_code == 200
    trashed = {"go2.json", "a-run", "a-run.log"} if with_runs else {"go2.json"}
    assert {file.name for file in trash.iterdir()} == trashed
    assert log_dir.exists() is not with_runs
    assert len(client.get("/api/runs").json()) == (0 if with_runs else 1)
    saved = json.loads((workspace.state_dir / "runs.json").read_text())
    assert len(saved) == (0 if with_runs else 1)


def test_a_run_that_names_another_folder_isnt_deleted(
    workspace: Workspace, trash: Path, tmp_path_factory
):
    """A workspace from someone else could list a run whose folder is one of yours."""
    other = tmp_path_factory.mktemp("documents") / "go2" / "a-run"
    add_ended_run(workspace, other)
    client = TestClient(create_app(workspace), base_url="http://localhost")

    assert delete_spec(client, with_runs=True).status_code == 409
    assert (other / "model_0.pt").exists()
    assert (workspace.root / "specs" / "go2.json").exists()
    assert not list(trash.iterdir())


def test_runs_behind_a_link_out_of_the_workspace_arent_deleted(
    workspace: Workspace, trash: Path, tmp_path_factory
):
    documents = tmp_path_factory.mktemp("documents")
    workspace.state_dir.mkdir(parents=True, exist_ok=True)
    (workspace.state_dir / "runs").symlink_to(documents, target_is_directory=True)
    add_ended_run(workspace, workspace.state_dir / "runs" / "go2" / "a-run")
    client = TestClient(create_app(workspace), base_url="http://localhost")

    response = delete_spec(client, with_runs=True)
    assert response.status_code == 409
    assert "is a link" in response.json()["detail"]
    assert (documents / "go2" / "a-run" / "model_0.pt").exists()
    assert not list(trash.iterdir())


def test_a_new_spec_doesnt_take_over_a_deleted_ones_runs(
    workspace: Workspace, trash: Path
):
    add_ended_run(workspace, workspace.state_dir / "runs" / "go2" / "a-run")
    client = TestClient(create_app(workspace), base_url="http://localhost")
    assert delete_spec(client).status_code == 200

    created = client.post("/api/specs", json={"name": "go2"}).json()
    assert (created["id"], created["name"]) == ("spec:specs/go2-2.json", "go2")
    assert client.get("/api/runs", params={"experiment": created["id"]}).json() == []


def test_nothing_trains_while_its_deleted(
    workspace: Workspace, trash: Path, monkeypatch: pytest.MonkeyPatch
):
    """Another tab could start a run while the files are being moved."""
    studio = Studio(workspace, Settings())
    refused = []

    def start_runs(path):
        with pytest.raises(HTTPException) as error:
            studio.start_run(SPEC_ID, 1, 1, "cpu")
        refused.append(error.value.status_code)
        path.unlink()

    monkeypatch.setattr(files, "send2trash", start_runs)
    asyncio.run(studio.delete_spec(SPEC_ID))
    assert refused == [409]


def test_only_specs_in_the_workspace_are_deleted(
    client: TestClient, workspace: Workspace, trash: Path, tmp_path_factory
):
    assert delete_spec(client, "code:walker").status_code == 400

    examples = tmp_path_factory.mktemp("examples")
    shutil.copy(workspace.root / "specs" / "go2.json", examples / "spec.json")
    workspace.search_roots.append(examples)
    listed = client.get("/api/experiments").json()["experiments"]
    example = next(e for e in listed if e["path"] == str(examples / "spec.json"))
    assert delete_spec(client, example["id"]).status_code == 409
    assert not list(trash.iterdir())


def test_a_file_that_cant_be_trashed_is_kept(
    client: TestClient, workspace: Workspace, monkeypatch
):
    def fail(path):
        raise PermissionError("no trash here")

    monkeypatch.setattr(files, "send2trash", fail)
    response = delete_spec(client)
    assert response.status_code == 409
    assert "no trash here" in response.json()["detail"]
    assert (workspace.root / "specs" / "go2.json").exists()


def test_a_new_spec_can_start_from_an_example(client: TestClient):
    examples = client.get("/api/experiments").json()["examples"]
    example = next(e for e in examples if e["id"] == "example:go2-walking")
    assert example["name"] == "Go2 Walking"
    created = client.post(
        "/api/specs", json={"name": "walking", "start_from": example["id"]}
    ).json()
    spec = client.get("/api/spec", params={"experiment": created["id"]}).json()["spec"]
    assert spec["name"] == "walking"
    assert any(m["class"] == "PositionActionManager" for m in spec["managers"])


def test_a_spec_exports_to_a_code_experiment(client: TestClient, workspace: Workspace):
    default = client.get("/api/spec/export", params={"experiment": SPEC_ID}).json()
    # Beside the specs folder, named after the spec
    assert default == {"folder": "go2", "exists": False}

    def export(**body):
        return client.post(
            "/api/spec/export",
            params={"experiment": SPEC_ID},
            json={"folder": "go2", **body},
        )

    exported = export().json()
    assert exported["files"] == [
        "environment.py",
        "eval.py",
        "pyproject.toml",
        "train.py",
    ]
    # The studio runs it the way it runs an example
    assert exported["experiment_id"] == "code:go2"
    experiments = client.get("/api/experiments").json()["experiments"]
    assert any(e["id"] == "code:go2" and not e["unsupported"] for e in experiments)
    source = (workspace.root / "go2" / "environment.py").read_text()
    assert "class Go2Env(ManagedEnvironment)" in source

    assert export().status_code == 409
    assert export(overwrite=True).status_code == 200


def test_a_spec_with_problems_doesnt_export(client: TestClient, spec: dict):
    spec["managers"] = [{"id": "nope", "class": "NoSuchManager"}]
    save_spec(client, spec)
    response = client.post(
        "/api/spec/export", params={"experiment": SPEC_ID}, json={"folder": "go2"}
    )
    assert response.status_code == 400
    assert "NoSuchManager" in response.json()["detail"]


"""
Robot previews, with the Genesis worker left out
"""


def test_robot_previews_are_cached_by_what_they_are_built_from(tmp_path: Path):
    previewer = Previewer(tmp_path / "previews")
    robot = {"morph": "URDF", "file": "go2.urdf", "pos": [0, 0, 0.4]}
    key = previewer.robot_key(robot, tmp_path)
    assert key == previewer.robot_key(dict(robot), tmp_path)
    assert key != previewer.robot_key({**robot, "morph": "MJCF"}, tmp_path)
    # Where it's placed is applied when posing it, so moving it doesn't build it again
    assert key == previewer.robot_key(
        {**robot, "pos": [0, 0, 0.5], "quat": [0, 0, 0, 1]}, tmp_path
    )

    # A file of the project's own is rebuilt when it changes
    (tmp_path / "go2.urdf").write_text("<robot/>")
    assert previewer.robot_key(robot, tmp_path) != key


def test_a_robot_is_rebuilt_when_a_file_it_uses_changes(tmp_path: Path):
    previewer = Previewer(tmp_path / "previews")
    meshes = tmp_path / "meshes"
    meshes.mkdir()
    (meshes / "hip.stl").write_text("solid hip")
    (tmp_path / "legs.xml").write_text('<mujoco><mesh file="hip.stl"/></mujoco>')
    (tmp_path / "robot.xml").write_text(
        '<mujoco><compiler meshdir="meshes"/><include file="legs.xml"/></mujoco>'
    )
    robot = {"morph": "MJCF", "file": "robot.xml"}
    key = previewer.robot_key(robot, tmp_path)
    assert key == previewer.robot_key(robot, tmp_path)
    os.utime(meshes / "hip.stl", (1, 1))
    with_new_mesh = previewer.robot_key(robot, tmp_path)
    assert with_new_mesh != key
    os.utime(tmp_path / "legs.xml", (1, 1))
    assert previewer.robot_key(robot, tmp_path) != with_new_mesh


def test_a_urdf_package_path_is_found_in_the_folders_above_it(tmp_path: Path):
    urdf = tmp_path / "go2" / "urdf" / "go2.urdf"
    mesh = tmp_path / "go2" / "meshes" / "hip.stl"
    for file in (urdf, mesh):
        file.parent.mkdir(parents=True)
    mesh.write_text("solid hip")
    urdf.write_text('<robot><mesh filename="package://go2/meshes/hip.stl"/></robot>')
    assert model_files(urdf) == sorted([urdf.resolve(), mesh.resolve()])


# Stands in for the preview worker: answers each request with the text it was sent, slowly
# the first time it runs. Like a library being imported, it prints something of its own first.
ECHO_WORKER = """
import json, pathlib, sys, time
started = pathlib.Path(sys.argv[1])
slow = not started.exists()
started.touch()
print("Compiling kernels...", flush=True)
for line in sys.stdin:
    if slow:
        time.sleep(0.5)
    request = json.loads(line)
    print(json.dumps({"ok": True, "result": request["args"]}), flush=True)
"""


def test_a_cancelled_request_doesnt_leave_its_reply_for_the_next(tmp_path: Path):
    class EchoPreviewer(Previewer):
        async def _worker(self):
            if self._process is None:
                self._process = await asyncio.create_subprocess_exec(
                    sys.executable, "-c", ECHO_WORKER, str(tmp_path / "started"),
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                )  # fmt: skip
            return self._process

    async def cancel_then_ask() -> dict:
        previewer = EchoPreviewer(tmp_path / "previews")
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(previewer._request("rays", asked="first"), 0.2)
        reply = await previewer._request("rays", asked="second")
        await previewer.shutdown()
        return reply

    assert asyncio.run(cancel_then_ask()) == {"asked": "second"}


def test_only_starting_poses_are_saved(tmp_path: Path):
    class CountingPreviewer(Previewer):
        requests = 0

        async def _request(self, kind, **args):
            self.requests += 1
            return {"links": [], "lowest": args["pos"][2]}

    robot = {"morph": "URDF", "file": "go2.urdf", "pos": [0, 0, 0.4]}

    def pose(previewer, robot, knee, is_starting_pose) -> dict:
        return asyncio.run(
            previewer.pose(robot, tmp_path, {"knee": knee}, is_starting_pose)
        )

    first = CountingPreviewer(tmp_path / "previews")
    starting_pose = pose(first, robot, -1.5, True)
    pose(first, robot, -1.0, False)
    pose(first, robot, -1.0, False)
    assert first.requests == 3

    # The next studio has it without asking Genesis, unless the robot has moved
    second = CountingPreviewer(tmp_path / "previews")
    assert pose(second, robot, -1.5, True) == starting_pose
    assert pose(second, {**robot, "pos": [0.0, 0.0, 0.4]}, -1.5, True) == starting_pose
    assert second.requests == 0
    assert pose(second, {**robot, "pos": [0, 0, 0.5]}, -1.5, True) != starting_pose
    assert second.requests == 1


def test_a_changed_robot_isnt_shown_in_its_old_starting_pose(tmp_path: Path):
    class NumberingPreviewer(Previewer):
        requests = 0

        async def _request(self, kind, **args):
            self.requests += 1
            return {"links": [], "lowest": self.requests}

    robot_file = tmp_path / "go2.urdf"
    robot_file.write_text("<robot name='go2'/>")
    previewer = NumberingPreviewer(tmp_path / "previews")

    def lowest(file: str) -> int:
        robot = {"morph": "URDF", "file": file}
        pose = previewer.pose(robot, tmp_path, {"knee": -1.5}, is_starting_pose=True)
        return asyncio.run(pose)["lowest"]

    assert lowest("go2.urdf") == 1
    assert lowest("go2.urdf") == 1
    assert lowest("a1.urdf") == 2
    os.utime(robot_file, ns=(0, 0))
    assert lowest("go2.urdf") == 3


def test_robot_glbs_are_only_served_from_the_cache(tmp_path: Path):
    previewer = Previewer(tmp_path / "previews")
    (tmp_path / "previews").mkdir()
    (tmp_path / "previews" / "abc123.glb").write_bytes(b"glTF")
    (tmp_path / "secret.glb").write_bytes(b"secret")
    assert previewer.robot_glb("abc123") == tmp_path / "previews" / "abc123.glb"
    assert previewer.robot_glb("../secret") is None
    assert previewer.robot_glb("missing") is None


def test_the_ground_height_is_measured_in_the_default_pose(tmp_path: Path):
    joints = {
        name: {"name": name, "type": "revolute", "dofs": [i]}
        for i, name in enumerate(["FL_hip", "FL_knee", "FR_knee", "tail"])
    }
    joints["base"] = {"name": "base", "type": "free", "dofs": [0, 1, 2, 3, 4, 5]}

    class FakePreviewer(Previewer):
        async def robot(self, robot, cwd):
            return "key", {"joints": list(joints.values())}

        async def pose(self, robot, cwd, joints, is_starting_pose=False):
            self.posed = joints
            # A hair under the millimetre, as Genesis's float32 measures a placed robot
            return {"links": [], "lowest": robot["pos"][2] - 0.3480000001}

    noisy = {"$obj": "NoisyValue", "args": {"value": 0.5, "noise": 0.1}}
    spec = {
        "scene": {"robot": {"file": "go2.urdf", "pos": [0, 0, 0.7]}},
        "managers": [
            {
                "class": "ActuatorManager",
                "args": {
                    "joint_names": ".*_(hip|knee)",
                    "default_pos": {"FL_knee": -1.0, ".*_knee": noisy, ".*": 0.1},
                },
            },
            {"class": "RewardManager", "args": {"default_pos": 9.0}},
        ],
    }
    previewer = FakePreviewer(tmp_path / "previews")
    assert asyncio.run(previewer.ground_height(spec, tmp_path)) == 0.348
    # The first pattern to match wins; a joint no manager covers is at 0
    assert previewer.posed == {
        "FL_hip": 0.1,
        "FL_knee": -1.0,
        "FR_knee": 0.5,
        "tail": 0.0,
    }


@pytest.mark.parametrize(
    "default_pos, expected",
    [
        (0.5, 0.5),
        # One tagged value is for every joint
        ({"$obj": "NoisyValue", "args": {"value": 0.5, "noise": 0.1}}, 0.5),
        ({".*": {"$obj": "NoisyValue", "args": {"value": 0.5}}}, 0.5),
        # Only a $obj has a value inside it
        ({".*": {"args": {"value": 0.5}}}, 0.0),
        ({".*": {"$code": "HIP", "args": {"value": 0.5}}}, 0.0),
        # "$" can start a pattern too, and only the spec's own tags are tags
        ({"$never": 0.1, "hip": 0.5}, 0.5),
        ({".*": True}, 0.0),
    ],
)
def test_the_default_pose_reads_values_as_the_spec_does(default_pos, expected: float):
    manager = {"class": "ActuatorManager", "args": {"default_pos": default_pos}}
    assert default_pose({"managers": [manager]}, ["hip"]) == {"hip": expected}


"""
Specs written by hand
"""


def test_a_spec_is_opened_with_what_it_leaves_out(client: TestClient):
    spec = client.get("/api/spec", params={"experiment": SPEC_ID}).json()["spec"]
    assert spec["scene"]["terrain"] == {"type": "plane"}
    assert spec["managers"] == []
    assert spec["training"]["num_envs"] == 64


@pytest.mark.parametrize(
    "text, problem",
    [("{", "couldn't be read"), ('{"schema_version": 1, "scene": {}}', "required")],
)
def test_a_broken_spec_says_whats_wrong(
    client: TestClient, workspace: Workspace, text: str, problem: str
):
    (workspace.root / "specs" / "go2.json").write_text(text)
    reply = client.get("/api/spec", params={"experiment": SPEC_ID})
    assert reply.status_code == 400
    assert problem in str(reply.json()["detail"])
