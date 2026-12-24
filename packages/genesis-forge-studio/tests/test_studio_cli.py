"""The ``gf-studio`` command."""

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from genesis_forge_studio import cli, server
from genesis_forge_studio.running import RunningStudio, StudioRegistry
from genesis_forge_studio.settings import Settings


@pytest.fixture
def opened(monkeypatch) -> list[str]:
    """The addresses that were opened, instead of opening them."""
    urls = []

    def open_studio(url: str, in_tab: bool = False) -> bool:
        urls.append(url)
        return not in_tab

    monkeypatch.setattr(cli, "open_studio", open_studio)
    return urls


def test_a_port_in_use_says_how_to_pick_another(monkeypatch, capsys, opened):
    with socket.create_server(("127.0.0.1", 0)) as other_app:
        port = other_app.getsockname()[1]
        monkeypatch.setattr("sys.argv", ["gf-studio", "--port", str(port)])
        with pytest.raises(SystemExit) as exited:
            cli.main()

    assert exited.value.code == 1
    error = capsys.readouterr().err
    assert f"Port {port} is already in use" in error
    assert f"--port {port + 1}" in error
    # The browser would have shown the other app
    assert opened == []


@pytest.fixture
def serve(monkeypatch):
    """Run the command without serving, and return a client for the app it would serve."""
    # Stands in for the check that the port is free, so no port is opened
    monkeypatch.setattr(cli, "_is_port_free", lambda host, port: True)
    served = []
    monkeypatch.setattr(
        server, "serve", lambda app, host, port, on_ready: served.append(app)
    )

    def serve(*arguments: str) -> TestClient:
        monkeypatch.setattr("sys.argv", ["gf-studio", "--no-browser", *arguments])
        cli.main()
        return TestClient(served[-1])

    return serve


def workspace_status(client: TestClient, host: str, **headers: str) -> int:
    """The status of a request sent to the studio by this host name."""
    return client.get(
        "/api/workspace", headers={"host": f"{host}:8765", **headers}
    ).status_code


def test_by_default_only_this_computer_is_answered(serve):
    client = serve()
    assert workspace_status(client, "localhost") == 200
    assert workspace_status(client, "127.0.0.1") == 200
    assert workspace_status(client, "192.168.1.20") == 400


def test_a_host_given_is_answered_too(serve, capsys):
    client = serve("--host", "192.168.1.20")
    assert "with no login" in capsys.readouterr().out
    assert workspace_status(client, "192.168.1.20") == 200
    assert workspace_status(client, "localhost") == 200
    assert workspace_status(client, "192.168.1.21") == 400


def test_other_sites_are_refused_when_served_on_every_address(serve):
    client = serve("--host", "0.0.0.0")
    status = workspace_status(client, "192.168.1.20", origin="https://evil.example")
    assert status == 403


def test_this_computers_names_are_answered_when_served_on_every_address(
    serve, monkeypatch
):
    monkeypatch.setattr(socket, "gethostname", lambda: "Workshop")
    client = serve("--host", "0.0.0.0", "--allow-host", "studio.example.com")
    for name in ("192.168.1.20", "workshop", "workshop.local", "studio.example.com"):
        assert workspace_status(client, name) == 200
    assert workspace_status(client, "evil.example") == 400


@pytest.mark.parametrize(
    "host, url",
    [
        ("127.0.0.1", "http://127.0.0.1:8765"),
        ("0.0.0.0", "http://localhost:8765"),
        ("::", "http://localhost:8765"),
        ("::1", "http://[::1]:8765"),
    ],
)
def test_the_url_can_be_opened_for_any_host(host, url):
    assert cli._studio_url(host, 8765) == url


def test_another_port_is_used_when_another_app_has_the_usual_one(monkeypatch):
    with socket.create_server(("127.0.0.1", 0)) as other_app:
        taken = other_app.getsockname()[1]
        monkeypatch.setattr(cli, "DEFAULT_PORT", taken)
        port = cli._pick_port(cli._argument_parser(), "127.0.0.1", None)
    assert port != taken


@pytest.fixture
def running(monkeypatch, opened):
    """Run the command while a studio is running. Returns the folders it was asked to open."""
    switched_to: list[Path] = []
    monkeypatch.setattr(
        RunningStudio, "open_workspace", lambda self, folder: switched_to.append(folder)
    )

    def run(*arguments: str, training: bool = False, unsaved_edits: bool = False):
        studio = RunningStudio("http://127.0.0.1:9", "/here", training, unsaved_edits)
        monkeypatch.setattr(StudioRegistry, "become_main", lambda self: studio)
        monkeypatch.setattr("sys.argv", ["gf-studio", *arguments])
        cli.main()
        return switched_to

    return run


def test_starting_it_again_opens_the_one_thats_running(running, opened, capsys):
    running()
    assert opened == ["http://127.0.0.1:9"]
    running("--port", "9000", "--no-browser")
    assert opened == ["http://127.0.0.1:9"]
    assert "quit it first" in capsys.readouterr().out


def test_a_running_studio_switches_workspace(running, tmp_path: Path):
    assert running("-w", str(tmp_path)) == [tmp_path.resolve()]


@pytest.mark.parametrize(
    "state, reason",
    [({"training": True}, "training"), ({"unsaved_edits": True}, "unsaved edits")],
)
def test_a_busy_studio_isnt_switched(
    running, opened, tmp_path: Path, capsys, state, reason
):
    assert running("-w", str(tmp_path), **state) == []
    assert reason in capsys.readouterr().out
    # It's still opened, to see what it's doing
    assert opened == ["http://127.0.0.1:9"]


@pytest.mark.parametrize(
    "arguments, quits_by_itself",
    [([], True), (["--browser"], False), (["--no-browser"], False)],
)
def test_only_an_app_window_quits_the_studio_when_it_closes(
    monkeypatch, opened, arguments, quits_by_itself
):
    monkeypatch.setattr(cli, "_is_port_free", lambda host, port: True)

    class Thread:
        """Runs its target right away."""

        def __init__(self, target, daemon):
            self.start = target

    monkeypatch.setattr(cli.threading, "Thread", Thread)
    lifetimes = []

    def serve(app, host, port, on_ready):
        on_ready()
        assert StudioRegistry().main_address.exists()
        lifetimes.append(app.state.studio.lifetime)

    monkeypatch.setattr(server, "serve", serve)
    monkeypatch.setattr("sys.argv", ["gf-studio", *arguments])
    cli.main()
    assert lifetimes[0].quits_by_itself is quits_by_itself
    # Its address is gone once it stops
    assert not StudioRegistry().main_address.exists()


def test_two_studios_dont_lose_each_others_settings(tmp_path: Path):
    a, b = tmp_path / "a", tmp_path / "b"
    first, second = Settings(), Settings()
    first.trust(a)
    second.trust(b)
    second.opened(b)
    first.opened(a)
    latest = Settings()
    assert latest.trusts(a) and latest.trusts(b)
    assert latest.recent == [str(a.resolve()), str(b.resolve())]


def test_the_real_command_serves_until_its_quit(tmp_path: Path):
    with socket.create_server(("127.0.0.1", 0)) as probe:
        port = probe.getsockname()[1]
    log_path = tmp_path / "output.log"
    with log_path.open("wb") as log:
        studio = subprocess.Popen(
            [
                sys.executable, "-m", "genesis_forge_studio.cli",
                "--no-browser", "--port", str(port), "--workspace", str(tmp_path),
            ],
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            stdout=log,
            stderr=subprocess.STDOUT,
        )  # fmt: skip
    try:
        with httpx.Client(
            base_url=f"http://127.0.0.1:{port}", trust_env=False
        ) as client:
            # Importing Genesis can take a minute the first time
            deadline = time.monotonic() + 120
            answered = False
            while not answered:
                output = log_path.read_text(encoding="utf-8", errors="replace")
                assert studio.poll() is None, output
                assert time.monotonic() < deadline, output
                try:
                    answered = client.get("/api/app").status_code == 200
                except httpx.TransportError:
                    time.sleep(0.2)
            assert client.post("/api/app/quit").is_success
        assert studio.wait(30) == 0
    finally:
        studio.kill()
