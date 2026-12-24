"""The ``gf-studio`` command."""

import socket
import webbrowser

import pytest
from fastapi.testclient import TestClient

from genesis_forge_studio import cli, server


def test_a_port_in_use_says_how_to_pick_another(monkeypatch, capsys):
    opened = []
    monkeypatch.setattr(webbrowser, "open", opened.append)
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
    monkeypatch.setattr(
        socket, "create_server", lambda *args, **kwargs: socket.socket()
    )
    served = []
    monkeypatch.setattr(server, "serve", lambda app, host, port: served.append(app))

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
