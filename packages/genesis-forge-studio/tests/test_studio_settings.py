"""Remembering workspaces, and switching to another while the studio runs."""

from pathlib import Path

from fastapi.testclient import TestClient

from genesis_forge_studio.server import create_app
from genesis_forge_studio.settings import MAX_RECENT, Settings, settings_path
from genesis_forge_studio.workspace import Workspace


def test_settings_are_in_the_xdg_config_folder(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert settings_path() == tmp_path / "genesis-forge-studio" / "settings.json"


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
        assert client.get("/api/workspace").json() == {"workspace": None, "recent": []}
        assert client.get("/api/experiments").status_code == 409

        new = tmp_path / "new"
        assert client.post("/api/workspace", json={"path": str(new)}).status_code == 400
        opened = client.post("/api/workspace", json={"path": str(new), "create": True})
        assert opened.json() == {"workspace": str(new.resolve()), "recent": []}
        assert client.get("/api/experiments").json()["experiments"] == []
    assert Settings().workspace == new.resolve()


def test_switching_workspaces(workspace: Workspace, tmp_path_factory):
    other = tmp_path_factory.mktemp("other")
    with TestClient(create_app(workspace), base_url="http://localhost") as client:
        assert client.get("/api/experiments").json()["experiments"]
        client.post("/api/workspace", json={"path": str(other)})
        assert client.get("/api/experiments").json()["experiments"] == []
        assert client.get("/api/workspace").json()["workspace"] == str(other.resolve())


def test_browsing_folders(workspace: Workspace):
    (workspace.root / ".hidden").mkdir()
    with TestClient(create_app(workspace), base_url="http://localhost") as client:
        listed = client.get("/api/folders").json()
        assert listed["path"] == str(workspace.root)
        assert listed["folders"] == ["specs", "walker"]
        assert (
            client.get("/api/folders", params={"path": "/no/such"}).status_code == 400
        )
