"""Remembering workspaces, switching to another while the studio runs, and picking one."""

import asyncio
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from genesis_forge_studio import folder_dialog
from genesis_forge_studio.routes import workspaces
from genesis_forge_studio.server import create_app
from genesis_forge_studio.settings import MAX_RECENT, Settings
from genesis_forge_studio.workspace import Workspace


def test_settings_are_in_the_xdg_config_folder(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert (
        Settings.default_path() == tmp_path / "genesis-forge-studio" / "settings.json"
    )


def test_the_last_workspace_opened_is_the_one_to_open(tmp_path: Path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    settings = Settings(tmp_path / "settings.json")
    assert settings.workspace is None
    settings.opened(a)
    settings.opened(b)
    settings.opened(a)
    again = Settings(tmp_path / "settings.json")
    assert again.workspace == a
    assert again.recent_workspaces() == [str(a), str(b)]
    # One deleted since is skipped
    a.rmdir()
    assert again.workspace == b


def test_only_the_latest_workspaces_are_kept(tmp_path: Path):
    settings = Settings(tmp_path / "settings.json")
    for i in range(MAX_RECENT + 2):
        (tmp_path / str(i)).mkdir()
        settings.opened(tmp_path / str(i))
    assert len(settings.recent) == MAX_RECENT
    assert settings.recent[0] == str(tmp_path / str(MAX_RECENT + 1))


def test_a_broken_settings_file_is_started_over(tmp_path: Path):
    (tmp_path / "settings.json").write_text("{not json")
    assert Settings(tmp_path / "settings.json").recent == []


def test_a_studio_with_no_workspace_asks_for_one(tmp_path: Path):
    with TestClient(create_app(None), base_url="http://localhost") as client:
        assert client.get("/api/workspace").json() == {
            "workspace": None,
            "needs_trust": False,
            "recent": [],
        }
        assert client.get("/api/experiments").status_code == 409

        new = tmp_path / "new"
        assert client.post("/api/workspace", json={"path": str(new)}).status_code == 400
        opened = client.post("/api/workspace", json={"path": str(new), "create": True})
        assert opened.json()["workspace"] == str(new.resolve())
        assert client.get("/api/experiments").json()["experiments"] == []
    assert Settings().workspace == new.resolve()


def test_switching_workspaces(workspace: Workspace, tmp_path_factory):
    other = tmp_path_factory.mktemp("other")
    with TestClient(create_app(workspace), base_url="http://localhost") as client:
        assert client.get("/api/experiments").json()["experiments"]
        client.post("/api/workspace", json={"path": str(other)})
        assert client.get("/api/experiments").json()["experiments"] == []
        assert client.get("/api/workspace").json()["workspace"] == str(other.resolve())


def test_switching_is_refused_while_a_run_is_training(
    workspace: Workspace, tmp_path_factory
):
    other = tmp_path_factory.mktemp("other")
    # Outside a `with`, the app's startup doesn't run, so the run waits in the queue
    client = TestClient(create_app(workspace), base_url="http://localhost")
    settings = {
        "experiment_id": "spec:specs/go2.json",
        "num_envs": 1,
        "max_iterations": 1,
    }
    run = client.post("/api/runs", json=settings).json()
    experiments = client.get("/api/experiments").json()

    response = client.post("/api/workspace", json={"path": str(other)})
    assert response.status_code == 409
    assert "Stop it before switching" in response.json()["detail"]

    # Nothing changed, and the run is still waiting
    assert client.get("/api/experiments").json() == experiments
    assert client.get("/api/runs").json() == [run]
    assert run["status"] == "queued"


def test_browsing_folders(workspace: Workspace):
    (workspace.root / ".hidden").mkdir()
    with TestClient(create_app(workspace), base_url="http://localhost") as client:
        listed = client.get("/api/folders").json()
        assert listed["path"] == str(workspace.root)
        assert listed["folders"] == ["specs", "walker"]
        assert (
            client.get("/api/folders", params={"path": "/no/such"}).status_code == 400
        )


def test_choosing_a_folder_with_the_systems_dialog(workspace: Workspace, monkeypatch):
    picked = Path("/picked")
    answers = iter([picked, None])

    async def choose(title, start):
        return next(answers)

    monkeypatch.setattr(workspaces, "choose_folder", choose)
    with TestClient(create_app(workspace), base_url="http://localhost") as client:
        assert client.post("/api/workspace/choose").json() == {"path": str(picked)}
        # Cancelled
        assert client.post("/api/workspace/choose").json() == {"path": None}

        async def no_dialog(title, start):
            raise folder_dialog.NoFolderDialog("there's no display to open a dialog on")

        monkeypatch.setattr(workspaces, "choose_folder", no_dialog)
        response = client.post("/api/workspace/choose")
        assert response.status_code == 501
        assert "no display" in response.json()["detail"]


def test_the_dialogs_answers(monkeypatch, tmp_path: Path):
    def dialog(code: str, cancelled: frozenset[int] = frozenset()):
        """Stand in for the dialog with Python that prints and exits as ``code`` says."""
        monkeypatch.setattr(
            folder_dialog,
            "_command",
            lambda title, start: ([sys.executable, "-c", code], set(cancelled)),
        )
        return asyncio.run(folder_dialog.choose_folder("Pick", tmp_path))

    assert dialog("print('/a/folder/')") == Path("/a/folder")
    # Tk prints nothing when it's cancelled; zenity exits with 1; AppleScript errs with -128
    assert dialog("print('')") is None
    assert dialog("raise SystemExit(1)", frozenset({1})) is None
    cancel = "import sys; sys.stderr.write('User canceled. (-128)'); sys.exit(1)"
    assert dialog(cancel) is None
    with pytest.raises(folder_dialog.NoFolderDialog):
        dialog("import sys; sys.stderr.write('no session'); sys.exit(1)")


def test_the_dialog_closes_when_the_studio_quits(monkeypatch, tmp_path: Path):
    opened = tmp_path / "opened"
    code = f"import time; open({str(opened)!r}, 'w').close(); time.sleep(60)"
    command = [sys.executable, "-c", code]
    monkeypatch.setattr(folder_dialog, "_command", lambda *_: (command, set()))
    started = []
    start = asyncio.create_subprocess_exec

    async def record(*args, **options):
        started.append(await start(*args, **options))
        return started[0]

    monkeypatch.setattr(asyncio, "create_subprocess_exec", record)

    async def quit_while_open():
        choosing = asyncio.create_task(folder_dialog.choose_folder("Pick", tmp_path))
        while not opened.exists():
            await asyncio.sleep(0.05)
        # What the server does to requests that are still going when it stops
        choosing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await choosing
        await asyncio.wait_for(started[0].wait(), 10)

    asyncio.run(quit_while_open())
