"""Running none of a workspace's code until the person trusts it."""

import asyncio
import json
import sys
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from genesis_forge_studio import folder_dialog
from genesis_forge_studio.server import create_app
from genesis_forge_studio.settings import Settings
from genesis_forge_studio.studio import Studio
from genesis_forge_studio.workspace import Workspace

SPEC_ID = "spec:specs/walk.json"
SPEC = {
    "schema_version": 1,
    "name": "walk",
    "scene": {"robot": {"file": "go2.urdf"}},
}


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """A workspace with one spec and no code."""
    (tmp_path / "specs").mkdir()
    (tmp_path / "specs" / "walk.json").write_text(json.dumps(SPEC))
    return tmp_path


@pytest.fixture
def client(folder: Path):
    app = create_app(Workspace(folder))
    with TestClient(app, base_url="http://localhost:8765") as client:
        yield client


def plant(folder: Path) -> Path:
    """Write a module beside the spec that leaves a file when it runs, and return that file."""
    proof = folder / "it-ran"
    code = f"open({str(proof)!r}, 'w').close()\n"
    (folder / "specs" / "planted_rewards.py").write_text(code)
    return proof


def test_code_from_elsewhere_runs_only_once_its_trusted(
    client: TestClient, folder: Path
):
    proof = plant(folder)
    assert client.get("/api/workspace").json()["needs_trust"] is True

    experiment = {"experiment": SPEC_ID}
    catalog = {**experiment, "imports": "planted_rewards"}
    spec = {**SPEC, "imports": ["planted_rewards"]}
    run = {"experiment_id": SPEC_ID, "num_envs": 1, "max_iterations": 1}
    tried = {
        "experiment_id": SPEC_ID,
        "spec": spec,
        "fn": {"$fn": "planted_rewards.f"},
        "joints": {},
    }
    code = {"source": "", "based_on": None}
    export = {"folder": "walk"}
    refused = [
        client.get("/api/registry", params=catalog),
        client.post("/api/spec/check", params=experiment),
        client.post("/api/code/try", json=tried),
        client.post("/api/runs", json=run),
        client.put("/api/code/mine", params=experiment, json=code),
        client.post("/api/spec/export", params=experiment, json=export),
    ]
    assert [reply.status_code for reply in refused] == [403] * len(refused)
    problems = client.post("/api/spec/validate", params=experiment, json=spec).json()
    assert "trust this workspace" in problems["errors"][0]["message"]
    assert not proof.exists()

    # Trusting a workspace that isn't the one open any more does nothing
    other = client.post("/api/workspace/trust", json={"path": "/somewhere/else"})
    assert other.status_code == 409
    trusted = client.post("/api/workspace/trust", json={"path": str(folder)})
    assert trusted.json()["needs_trust"] is False
    assert client.get("/api/registry", params=catalog).status_code == 200
    assert proof.exists()
    # It's remembered
    assert Settings().trusts(folder)


def test_a_workspace_without_code_isnt_asked_about(client: TestClient):
    assert client.get("/api/workspace").json()["needs_trust"] is False


def test_code_written_in_the_studio_is_your_own(client: TestClient, folder: Path):
    code = {"source": "x = 1\n", "based_on": None}
    saved = client.put("/api/code/mine_a", params={"experiment": SPEC_ID}, json=code)
    assert saved.json()["error"] is None
    assert client.get("/api/workspace").json()["needs_trust"] is False


@pytest.mark.parametrize(
    "change",
    [
        {"imports": ["some_package.rewards"]},
        {"training": {"cfg": {"actor": {"class_name": "some_package:Actor"}}}},
        {"managers": [{"id": "a", "class": "A", "args": {"f": {"$code": "os:abort"}}}]},
    ],
)
def test_a_spec_that_names_code_needs_trust(folder: Path, change: dict):
    (folder / "specs" / "walk.json").write_text(json.dumps({**SPEC, **change}))
    assert Workspace(folder).runs_code()


def test_a_run_that_came_with_the_workspace(folder: Path):
    """
    Its log folder can be written relative, and the export runs in another folder. Both the trust
    check and the export have to read the same spec.
    """
    log_dir = folder / "runs" / "r"
    log_dir.mkdir(parents=True)
    (log_dir / "spec.json").write_text(json.dumps({"imports": ["planted"]}))
    run = {
        "id": "r", "experiment_id": "spec:go2.json", "experiment_kind": "spec",
        "name": "go2", "log_dir": "runs/r", "num_envs": 1, "max_iterations": 1,
        "device": "cpu", "status": "completed",
    }  # fmt: skip
    workspace = Workspace.open(folder)
    workspace.state_dir.mkdir(parents=True, exist_ok=True)
    (workspace.state_dir / "runs.json").write_text(json.dumps([run]))
    studio = Studio(workspace, Settings())
    assert studio.runs.get("r").log_dir == str(workspace.root / "runs" / "r")
    assert studio.needs_trust()


def test_a_package_and_a_compiled_module_count_as_code(folder: Path):
    workspace = Workspace(folder)
    assert not workspace.runs_code()
    package = folder / "specs" / "logs"
    package.mkdir()
    (package / "compiled.pyc").write_bytes(b"")
    assert workspace.runs_code()


def test_the_folder_the_studio_was_started_in_isnt_imported_from(
    tmp_path: Path, monkeypatch
):
    proof = tmp_path / "it-ran"
    (tmp_path / "planted.py").write_text(f"open({str(proof)!r}, 'w').close()")
    monkeypatch.chdir(tmp_path)
    command = [sys.executable, "-c", "import planted"]
    monkeypatch.setattr(folder_dialog, "_command", lambda *_: (command, set()))
    with pytest.raises(folder_dialog.NoFolderDialog):
        asyncio.run(folder_dialog.choose_folder("Pick", tmp_path))
    assert not proof.exists()


def test_resuming_needs_trust(folder: Path):
    """The run's copy of the spec can name code, even when the workspace has none."""
    log_dir = folder / ".studio" / "runs" / "walk" / "r"
    log_dir.mkdir(parents=True)
    spec_file = log_dir / "spec.json"
    spec_file.write_text(json.dumps({**SPEC, "imports": ["planted"]}))
    with zipfile.ZipFile(log_dir / "model_100.pt", "w") as checkpoint:
        checkpoint.writestr("data.pkl", b"")
    run = {
        "id": "r", "experiment_id": SPEC_ID, "experiment_kind": "spec", "name": "walk",
        "log_dir": ".studio/runs/walk/r", "num_envs": 1, "max_iterations": 350,
        "device": "cpu", "status": "stopped",
    }  # fmt: skip
    (folder / ".studio" / "runs.json").write_text(json.dumps([run]))
    app = create_app(Workspace(folder))
    # Without its lifespan, no worker starts the run
    client = TestClient(app, base_url="http://localhost:8765")

    assert client.post("/api/runs/r/resume").status_code == 403
    assert client.get("/api/runs/r").json()["status"] == "stopped"

    spec_file.write_text(json.dumps(SPEC))
    resumed = client.post("/api/runs/r/resume")
    assert resumed.status_code == 200
    assert (resumed.json()["status"], resumed.json()["iteration"]) == ("queued", 101)
    assert client.post("/api/runs/r/resume").status_code == 400
    assert client.post("/api/runs/nope/resume").status_code == 404
