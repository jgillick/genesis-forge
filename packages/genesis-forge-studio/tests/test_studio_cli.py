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

from genesis_forge_studio import cli, mcp_bridge, server
from genesis_forge_studio.files import WorkspaceLock
from genesis_forge_studio.running import RunningStudio, StudioRegistry
from genesis_forge_studio.settings import Settings
from genesis_forge_studio.workspace import Workspace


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


@pytest.mark.parametrize(
    "taken_on, host", [("0.0.0.0", "127.0.0.1"), ("127.0.0.1", "0.0.0.0")]
)
def test_a_port_taken_on_other_addresses_isnt_free(taken_on, host):
    with socket.create_server((taken_on, 0)) as other_app:
        port = other_app.getsockname()[1]
        assert not cli._is_port_free(host, port)
    assert cli._is_port_free(host, port)


@pytest.fixture
def running(monkeypatch, opened):
    """Run the command while a studio is running. Returns the folders it was asked to open."""
    switched_to: list[Path] = []
    expected_pages: list[bool] = []
    monkeypatch.setattr(
        RunningStudio, "open_workspace", lambda self, folder: switched_to.append(folder)
    )

    def run(*arguments: str, training: bool = False, unsaved_edits: bool = False):
        studio = RunningStudio(
            "http://127.0.0.1:9", "/here", training, unsaved_edits, 1
        )
        monkeypatch.setattr(
            RunningStudio,
            "expect_page",
            lambda self, stays_open: expected_pages.append(stays_open),
        )
        monkeypatch.setattr(StudioRegistry, "become_main", lambda self: studio)
        monkeypatch.setattr("sys.argv", ["gf-studio", *arguments])
        cli.main()
        return switched_to

    run.expected_pages = expected_pages
    return run


def test_starting_it_again_opens_the_one_thats_running(running, opened, capsys):
    running()
    assert opened == ["http://127.0.0.1:9"]
    running("--port", "9000", "--no-browser")
    assert opened == ["http://127.0.0.1:9"]
    assert "quit it first" in capsys.readouterr().out


def test_the_running_studio_is_told_a_page_is_coming(running):
    running()
    running("--browser")
    running("--no-browser")
    assert running.expected_pages == [False, True]


def test_a_new_studio_starts_when_the_running_one_is_quitting(
    monkeypatch, opened, capsys
):
    """It still answered a moment ago, but it's gone before the page opens."""
    quitting = RunningStudio("http://127.0.0.1:9", None, False, False, 1)
    answers = [quitting, None]

    def refuse(self, stays_open):
        raise httpx.ConnectError("gone")

    monkeypatch.setattr(StudioRegistry, "become_main", lambda self: answers.pop(0))
    monkeypatch.setattr(RunningStudio, "expect_page", refuse)
    monkeypatch.setattr(cli, "_is_port_free", lambda host, port: True)
    served = []
    monkeypatch.setattr(server, "serve", lambda app, *args: served.append(app))
    monkeypatch.setattr("sys.argv", ["gf-studio"])
    cli.main()
    assert len(served) == 1
    assert "already running" not in capsys.readouterr().out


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
    [
        ([], True),
        (["--browser"], False),
        (["--no-browser"], False),
        (["--from-shortcut"], True),
        (["--from-shortcut", "--browser"], True),
    ],
)
def test_which_studios_quit_when_their_page_closes(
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


def test_the_last_workspace_can_be_in_use(serve, tmp_path: Path, capsys):
    """Then the studio starts without one, and asks. Nobody sees an error from the app's icon."""
    Settings().opened(tmp_path)
    lock = WorkspaceLock(Workspace.open(tmp_path).state_dir)
    lock.acquire()
    try:
        client = serve()
        assert client.app.state.studio.workspace_info()["workspace"] is None
        assert "already open in another copy" in capsys.readouterr().out
        # When it was asked for, it's an error
        with pytest.raises(SystemExit):
            serve("-w", str(tmp_path))
        assert "Pick another folder with -w" in capsys.readouterr().err
    finally:
        lock.release()


@pytest.mark.parametrize("arguments", [["-w", "DIR", "mcp"], ["mcp", "-w", "DIR"]])
def test_an_assistants_workspace_can_be_given_either_side(monkeypatch, arguments):
    given = []
    monkeypatch.setattr(mcp_bridge, "run_bridge", given.append)
    monkeypatch.setattr("sys.argv", ["gf-studio", *arguments])
    cli.main()
    assert given == [Path("DIR")]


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
