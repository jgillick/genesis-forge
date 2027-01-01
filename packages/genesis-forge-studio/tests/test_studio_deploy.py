"""Exporting a trained run for a robot. The export itself, which builds Genesis, is faked."""

import asyncio
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from test_studio_mcp import call, error, result, studio  # noqa: F401

from genesis_forge.spec import Spec
from genesis_forge_studio import deploy, export_run
from genesis_forge_studio.checkpoints import require_safe_checkpoint
from genesis_forge_studio.one_off import run_module
from genesis_forge_studio.runs import Run
from genesis_forge_studio.server import create_app
from genesis_forge_studio.settings import Settings
from genesis_forge_studio.workspace import Workspace

SPEC_ID = "spec:specs/go2.json"
LONG_AGO = 1_000_000_000


def add_run(manager, workspace: Workspace, **changes) -> Run:
    """A finished run with two checkpoints, whose spec uses a robot and a module of its own."""
    log_dir = workspace.state_dir / "runs" / "go2" / "r"
    log_dir.mkdir(parents=True, exist_ok=True)
    spec = json.loads((workspace.root / "specs" / "go2.json").read_text())
    spec["imports"] = ["my_rewards"]
    (log_dir / "spec.json").write_text(json.dumps(spec))
    for name in ("model_0.pt", "model_50.pt"):
        # torch saves a zip file
        zipfile.ZipFile(log_dir / name, "w").close()
    for name in ("go2.urdf", "my_rewards.py"):
        file = workspace.root / "specs" / name
        file.write_text("")
        os.utime(file, (LONG_AGO, LONG_AGO))
    options = {
        "id": "r",
        "experiment_id": SPEC_ID,
        "experiment_kind": "spec",
        "name": "my go2",
        "log_dir": str(log_dir),
        "num_envs": 1,
        "max_iterations": 1,
        "device": "cpu",
        "status": "completed",
        "started_at": time.time(),
    }
    run = Run(**{**options, **changes})
    manager.runs[run.id] = run
    return run


@pytest.fixture
def exports(monkeypatch) -> list[dict]:
    """Fake the export, which writes the files it's asked for. Returns what it was given."""
    calls: list[dict] = []

    async def fake(module, log_dir, *args, cwd):
        options = dict(zip(args[::2], args[1::2], strict=True))
        calls.append({"module": module, "log_dir": log_dir, "cwd": cwd, **options})
        for option in ("--out", "--kit"):
            if option in options:
                path = Path(options[option])
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(option)
        return {"ok": True, "warnings": ["velocity: hard to measure"]}

    monkeypatch.setattr(deploy, "run_module", fake)
    return calls


@pytest.fixture
def client(workspace: Workspace):
    with TestClient(create_app(workspace), base_url="http://127.0.0.1:8765") as client:
        yield client


@pytest.fixture
def run(client: TestClient, workspace: Workspace) -> Run:
    return add_run(client.app.state.studio.runs, workspace)


def export(client: TestClient, contents="bundle", checkpoint="model_50.pt"):
    body = {"checkpoint": checkpoint, "contents": contents}
    return client.post("/api/runs/r/deploy", json=body)


@pytest.mark.parametrize(
    ("contents", "file", "written"),
    [("bundle", "my-go2.gfb", "--out"), ("starter_kit", "my-go2.zip", "--kit")],
)
def test_an_export_can_be_downloaded(client, run, exports, contents, file, written):
    made = export(client, contents)
    assert made.status_code == 200
    assert made.json()["file"] == file
    assert made.json()["warnings"] == ["velocity: hard to measure"]

    download = client.get(f"/api/runs/r/deploy/model_50.pt/{file}")
    assert download.text == written
    assert f'filename="{file}"' in download.headers["content-disposition"]


def test_the_spec_is_exported_from_its_own_folder(client, run, exports, workspace):
    export(client)
    assert exports[0]["module"] == "export_run"
    assert exports[0]["cwd"] == (workspace.root / "specs").resolve()
    assert exports[0]["--checkpoint"] == "model_50.pt"
    assert "--kit" not in exports[0]


def test_what_cant_be_exported(client, run, exports, workspace):
    assert export(client, checkpoint="model_7.pt").status_code == 404
    assert export(client, checkpoint="../../secret.pt").status_code == 404
    add_run(client.app.state.studio.runs, workspace, experiment_kind="code")
    refused = export(client)
    assert refused.status_code == 400
    assert "code experiment" in refused.json()["detail"]
    assert exports == []


def test_nothing_is_exported_until_the_workspace_is_trusted(
    client, run, exports, monkeypatch
):
    monkeypatch.setattr(Settings, "trusts", lambda self, folder: False)
    assert export(client).status_code == 403
    assert exports == []


def test_a_run_whose_spec_names_code_needs_trust(
    client, run, exports, workspace, monkeypatch
):
    """Even when the workspace has no other code, like once the module is deleted."""
    monkeypatch.setattr(Settings, "trusts", lambda self, folder: False)
    for code in workspace.root.rglob("*.py"):
        code.unlink()
    assert not workspace.runs_code()
    assert client.get("/api/workspace").json()["needs_trust"] is True
    assert export(client).status_code == 403
    assert exports == []

    spec_file = Path(run.log_dir) / "spec.json"
    spec = json.loads(spec_file.read_text())
    spec_file.write_text(json.dumps({**spec, "imports": []}))
    assert client.get("/api/workspace").json()["needs_trust"] is False
    assert export(client).status_code == 200


def test_a_checkpoint_that_runs_code_is_refused(tmp_path):
    proof = tmp_path / "it-ran"

    class Planted:
        def __reduce__(self):
            return (Path.touch, (proof,))

    trained = tmp_path / "model_0.pt"
    weights = {"actor_state_dict": {"weight": torch.ones(2)}, "iter": 0, "infos": None}
    torch.save(weights, trained)
    require_safe_checkpoint(trained)

    planted = tmp_path / "model_1.pt"
    torch.save({**weights, "infos": Planted()}, planted)
    # The export checks it before anything else, so no environment is built here
    with pytest.raises(ValueError, match="model_1.pt is damaged, or has something"):
        export_run.export(tmp_path, planted.name, tmp_path / "go2.gfb", None)
    assert not proof.exists()


def test_only_exports_can_be_downloaded(client, run):
    log_dir = Path(run.log_dir)
    (log_dir / "deploy" / "model_50").mkdir(parents=True)
    (log_dir / "deploy" / "model_50" / "notes.txt").write_text("")
    for path in ("model_50/notes.txt", "model_50/go2.gfb"):
        assert client.get(f"/api/runs/r/deploy/{path}").status_code == 404


def test_a_failed_export_says_why(client, run, monkeypatch):
    async def fail(*args, **kwargs):
        return {"ok": False, "error": "The exported policy doesn't match"}

    monkeypatch.setattr(deploy, "run_module", fail)
    failed = export(client)
    assert failed.status_code == 422
    assert failed.json()["detail"] == "The exported policy doesn't match"


@pytest.mark.parametrize("name", ["go2.urdf", "my_rewards.py"])
def test_files_changed_since_training_are_pointed_out(
    client, run, exports, workspace, name
):
    unchanged = export(client).json()["warnings"]
    assert len(unchanged) == 1

    later = run.started_at + 60
    os.utime(workspace.root / "specs" / name, (later, later))
    warnings = export(client).json()["warnings"]
    assert f"changed since the run started: {name}." in warnings[-1]


def test_the_tool_exports_the_latest_checkpoint(call, studio, workspace, exports):  # noqa: F811
    run = add_run(studio.runs, workspace)
    made = result(call("deploy_run", run_id="r"))
    assert Path(made["path"]).as_posix().endswith("deploy/model_50/my-go2.zip")
    assert made["download"] == "/api/runs/r/deploy/model_50.pt/my-go2.zip"
    for checkpoint in Path(run.log_dir).glob("model_*.pt"):
        checkpoint.unlink()
    assert "hasn't saved a checkpoint" in error(call("deploy_run", run_id="r"))


def test_the_export_script_ends_with_its_result(monkeypatch, capsys):
    args = ["export_run", "logs", "--checkpoint", "model_0.pt", "--out", "go2.gfb"]
    monkeypatch.setattr(sys, "argv", args)

    monkeypatch.setattr(export_run, "export", lambda *args: ["look out"])
    export_run.main()
    printed = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert printed == {"ok": True, "warnings": ["look out"]}

    def fail(*args):
        raise ValueError("no such robot")

    monkeypatch.setattr(export_run, "export", fail)
    export_run.main()
    printed = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert (printed["ok"], printed["error"]) == (False, "no such robot")
    assert "ValueError" in printed["output"]


def test_a_module_that_crashes_is_reported(tmp_path):
    # It's run without the arguments it needs
    reply = asyncio.run(run_module("export_run", cwd=tmp_path))
    assert reply["ok"] is False
    assert "exited with code 2" in reply["error"]
    assert "usage" in reply["output"]


@pytest.mark.parametrize(
    "checkpoint, iteration", [("model_0.pt", 0), ("model_150.pt", 150), ("best.pt", 0)]
)
def test_a_checkpoint_name_says_its_iteration(checkpoint, iteration):
    """A curriculum's values are set from it before the bundle is written."""
    assert export_run.checkpoint_iteration(checkpoint) == iteration


def spec_with_curriculum(items: dict) -> Spec:
    managers = [
        {"id": "obs", "class": "ObservationManager", "args": {"cfg": {}}},
        {"id": "rewards", "class": "RewardManager", "args": {"cfg": {}}},
        {"id": "curriculum", "class": "CurriculumManager", "args": {"cfg": items}},
    ]
    return Spec.from_dict(
        {
            "schema_version": 1,
            "name": "go2",
            "scene": {"robot": {"file": "go2.urdf"}},
            "managers": managers,
        }
    )


def curriculum_item(target: str, when: bool = False, **amount) -> dict:
    args = {"target": {"$ref": target}, "param": "noise", **amount}
    item = {"fn": {"$fn": "curriculum.fn_param", "args": args}}
    if when:
        item["when"] = {"$fn": "curriculum.reward_at_least", "args": {}}
    return item


@pytest.mark.parametrize(
    "item, is_warned_about",
    [
        (curriculum_item("obs.cfg.imu", iterations={"10": 1.0}), False),
        (curriculum_item("obs.cfg.imu", increment=0.1), True),
        (curriculum_item("obs.cfg.imu", when=True, iterations={"10": 1.0}), True),
        # What the policy doesn't observe isn't in the bundle
        (curriculum_item("rewards.cfg.height", increment=0.1), False),
        ({"fn": {"$fn": "my_curriculum.harder"}}, True),
    ],
)
def test_changes_an_export_may_be_missing(item, is_warned_about):
    warnings = export_run.unrestored_changes(spec_with_curriculum({"harder": item}))
    assert len(warnings) == is_warned_about
    assert all("The curriculum's harder" in warning for warning in warnings)
