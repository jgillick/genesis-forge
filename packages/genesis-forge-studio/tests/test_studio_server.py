"""The server itself: who it answers, and how it reports what Genesis couldn't build."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from genesis_forge_studio import server
from genesis_forge_studio.preview import PreviewError
from genesis_forge_studio.server import create_app
from genesis_forge_studio.workspace import Workspace


@pytest.fixture
def client(workspace: Workspace):
    with TestClient(create_app(workspace), base_url="http://localhost:8765") as client:
        yield client


def test_requests_from_this_computer_are_answered(client: TestClient):
    assert client.get("/api/experiments").status_code == 200
    # The Vite dev server, on a port of its own
    response = client.post(
        "/api/spec/validate", json={}, headers={"origin": "http://localhost:5173"}
    )
    assert response.status_code == 200
    response = client.get("/api/experiments", headers={"host": "[::1]:8765"})
    assert response.status_code == 200


def test_another_name_for_this_computer_is_refused(client: TestClient):
    # What a page that points its own name at 127.0.0.1 sends
    response = client.get("/api/experiments", headers={"host": "evil.example:8765"})
    assert response.status_code == 400


def test_another_sites_requests_are_refused(client: TestClient):
    response = client.put(
        "/api/code/mine",
        params={"experiment": "spec:specs/go2.json"},
        json={"source": "import os"},
        headers={"origin": "https://evil.example"},
    )
    assert response.status_code == 403
    # Reading the catalog imports modules, so it's refused too
    response = client.get("/api/registry", headers={"origin": "https://evil.example"})
    assert response.status_code == 403


def test_a_page_with_no_origin_of_its_own_is_refused(client: TestClient):
    # What a sandboxed frame or a local file sends
    response = client.get("/api/experiments", headers={"origin": "null"})
    assert response.status_code == 403


@pytest.mark.parametrize(
    ("method", "path"), [("GET", "/tensorboard/"), ("POST", "/api/runs")]
)
def test_tensorboard_and_training_are_refused_to_others(
    client: TestClient, method: str, path: str
):
    other_host = client.request(method, path, headers={"host": "evil.example:8765"})
    assert other_host.status_code == 400
    other_site = client.request(
        method, path, headers={"origin": "https://evil.example"}
    )
    assert other_site.status_code == 403


def test_other_sites_are_refused_when_any_host_is_answered(workspace: Workspace):
    app = create_app(workspace, any_address=True)
    with TestClient(app, base_url="http://192.168.1.20:8765") as client:
        response = client.get(
            "/api/experiments", headers={"origin": "https://evil.example"}
        )
        assert response.status_code == 403


def test_an_image_or_script_on_another_site_cant_reach_the_api(client: TestClient):
    # Browsers send these with no origin
    elsewhere = {"sec-fetch-site": "cross-site"}
    for path in ("/api/registry", "/mcp", "/tensorboard/"):
        assert client.get(path, headers=elsewhere).status_code == 403
    # A link to the studio still opens it
    assert client.get("/", headers=elsewhere).status_code != 403


def test_another_site_cant_show_the_studio_in_a_frame(client: TestClient):
    policy = client.get("/api/workspace").headers["content-security-policy"]
    assert policy == "frame-ancestors 'self'"


def test_a_name_pointed_at_this_computer_is_refused_on_every_address(
    workspace: Workspace,
):
    app = create_app(workspace, any_address=True)
    with TestClient(app, base_url="http://192.168.1.20:8765") as client:
        assert client.get("/api/experiments").status_code == 200
        rebound = client.get("/api/experiments", headers={"host": "evil.example:8765"})
        assert rebound.status_code == 400


def test_a_preview_genesis_cant_build_is_reported(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    async def fail(pattern):
        raise PreviewError("no such pattern 'Nope'")

    monkeypatch.setattr(client.app.state.studio.previewer, "rays", fail)
    response = client.post("/api/preview/rays", json={"pattern": {"type": "Nope"}})
    assert response.status_code == 422
    assert response.json() == {"detail": "no such pattern 'Nope'"}


def test_a_host_it_was_told_to_answer_to(workspace: Workspace):
    app = create_app(workspace, ("localhost", "studio.lan"))
    with TestClient(app, base_url="http://studio.lan:8765") as client:
        assert client.get("/api/experiments").status_code == 200
        response = client.post(
            "/api/spec/validate", json={}, headers={"origin": "http://studio.lan:8765"}
        )
        assert response.status_code == 200


@pytest.mark.parametrize(
    "path", ["//evil/share/page.png", "/%5C%5Cevil%5Cshare%5Cpage.png", "/../secret"]
)
def test_only_the_studios_own_files_are_looked_for(path, monkeypatch, tmp_path: Path):
    static = tmp_path / "static"
    (static / "assets").mkdir(parents=True)
    (static / "index.html").write_text("the page")
    (static / "icon.svg").write_text("the icon")
    (tmp_path / "secret").write_text("a secret")
    monkeypatch.setattr(server, "STATIC_DIR", static)
    app = create_app(None)
    looked_for = []
    is_file = Path.is_file

    def record(self):
        looked_for.append(self)
        return is_file(self)

    monkeypatch.setattr(Path, "is_file", record)
    client = TestClient(app, base_url="http://localhost")
    assert client.get("/icon.svg").text == "the icon"
    # Joined by hand, since the client would tidy up the path
    assert client.get(f"http://localhost/{path}").text == "the page"
    assert all(file.is_relative_to(static) for file in looked_for)


def test_the_browser_never_saves_the_page(monkeypatch, tmp_path: Path):
    static = tmp_path / "static"
    (static / "assets").mkdir(parents=True)
    (static / "index.html").write_text("the page")
    monkeypatch.setattr(server, "STATIC_DIR", static)
    client = TestClient(create_app(None), base_url="http://localhost")
    assert client.get("/").headers["cache-control"] == "no-store"
