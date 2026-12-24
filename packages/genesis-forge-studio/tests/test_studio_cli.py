"""The ``gf-studio`` command."""

import socket
import webbrowser

import pytest

from genesis_forge_studio import cli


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
