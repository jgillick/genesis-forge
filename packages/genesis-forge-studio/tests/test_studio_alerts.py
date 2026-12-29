"""Alerts about runs that finish or fail, and the notifications that show them."""

import asyncio
import os
import plistlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from genesis_forge_studio import notifications
from genesis_forge_studio.alerts import MAX_MESSAGE_LENGTH, Alerts
from genesis_forge_studio.runs import Run, RunManager
from genesis_forge_studio.server import create_app
from genesis_forge_studio.settings import Settings
from genesis_forge_studio.workspace import Workspace

FINISHES = "print('Learning iteration 1499/1500')"
FAILS = "print('Loading'); raise ValueError('No link named <foot>')"


def ended_run(status: str = "completed", **fields) -> Run:
    times = {"started_at": 0, "ended_at": 7500, "iteration": 1500, **fields}
    return Run(
        "1",
        "spec:specs/go2.json",
        "spec",
        "Go2",
        "/logs",
        1,
        1500,
        "cpu",
        status,
        **times,
    )


def wait_for(notified: list, count: int) -> None:
    """Notifications are shown from a thread."""
    deadline = time.monotonic() + 5
    while len(notified) < count:
        assert time.monotonic() < deadline, notified
        time.sleep(0.01)


@pytest.fixture
def alerts() -> Alerts:
    return Alerts(Settings(), lambda experiment_id: False)


def test_a_run_that_ends_shows_an_alert(workspace: Workspace, alerts, notified):
    async def train(code: str) -> None:
        manager = RunManager(workspace, alerts)
        manager.start()
        run = manager.create(workspace.experiment("spec:specs/go2.json"), 16, 3, "cpu")
        run.command = [sys.executable, "-c", code]
        while run.ended_at is None:
            await asyncio.sleep(0.02)
        await manager.shutdown()

    asyncio.run(train(FINISHES))
    wait_for(notified, 2)
    assert notified[0] == ("ask",)
    message = "Trained 1,500 iterations in less than a minute."
    assert notified[1] == ("go2 finished", message)
    asyncio.run(train(FAILS))
    wait_for(notified, 4)
    assert notified[3] == ("go2 failed", "ValueError: No link named <foot>")
    assert alerts.count == 2


@pytest.mark.parametrize("status", ["stopped", "interrupted"])
def test_a_run_you_stop_shows_none(alerts, status):
    alerts.run_ended(ended_run(status), [])
    assert alerts.count == 0


def test_the_messages(alerts):
    assert alerts._summary(ended_run()) == "Trained 1,500 iterations in 2 h 5 min."
    # Other training libraries don't say how far they got
    other_library = ended_run(iteration=0, ended_at=300)
    assert alerts._summary(other_library) == "Trained for 5 min."
    output = [
        "genesis.GenesisException: Out of memory",
        "Exception ignored in: <function _x>",
        "Traceback (most recent call last):",
        '  File "robot.py", line 3, in __del__',
        "AttributeError: 'Robot' object has no attribute 'scene'",
        "",
        "[studio] exited with code 1",
    ]
    assert alerts._error(output) == "genesis.GenesisException: Out of memory"
    # Python can ignore one before the error that ends the run, too
    assert alerts._error([*output[1:5], output[0]]) == output[0]
    assert alerts._error(["ValueError: a\0b"]) == "ValueError: ab"
    assert alerts._error(["Bad flag", "[studio] exited with code 2"], 2) == "Bad flag"
    in_studio = "[studio] the run failed in the studio: OSError: No uv"
    assert alerts._error([in_studio]) == "OSError: No uv"
    assert alerts._error(["[studio] exited with code 1"]).startswith("It stopped")
    assert len(alerts._error([f"ValueError: {'x' * 999}"])) == MAX_MESSAGE_LENGTH


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no signals")
def test_the_message_for_a_run_the_system_ended(alerts):
    progress = ["Learning iteration 12/1500"]
    # Directly, and through uv
    for exit_code in (-9, 137):
        assert "ran out of memory" in alerts._error(progress, exit_code)
    assert alerts._error(progress, 139) == "The system ended it (SIGSEGV)."
    # An error says more
    assert (
        alerts._error(["ValueError: no foot", *progress], 134) == "ValueError: no foot"
    )
    for exit_code in (None, 1, 128, 255):
        assert alerts._error(progress, exit_code) == progress[0]


def test_no_alert_for_the_runs_youre_looking_at(workspace: Workspace, notified):
    app = create_app(workspace)
    alerts = app.state.studio.alerts
    with TestClient(app, base_url="http://localhost") as client:

        def look_at(experiment_id: str | None) -> None:
            body = {"unsaved_edits": False, "watching": experiment_id}
            client.post("/api/app/pages/a", json=body).raise_for_status()

        look_at("spec:specs/go2.json")
        alerts.run_ended(ended_run(), [])
        assert alerts.count == 0
        look_at("code:walker")
        alerts.run_ended(ended_run(), [])
        look_at(None)
        alerts.run_ended(ended_run(), [])
        assert client.get("/api/app").json()["alert_count"] == 2


def test_turning_alerts_off(workspace: Workspace, notified):
    app = create_app(workspace)
    alerts = app.state.studio.alerts
    with TestClient(app, base_url="http://localhost") as client:
        client.put("/api/app/alerts", json={"on": False}).raise_for_status()
        page = client.post("/api/app/pages/a", json={"unsaved_edits": False})
        assert page.json()["alerts"] is False
    alerts.run_started()
    alerts.run_ended(ended_run(), [])
    assert alerts.count == 0
    assert notified == []
    # The next studio remembers it, and opening a workspace doesn't change it
    settings = Settings()
    settings.opened(workspace.root)
    assert Settings().alerts is False


def test_turning_alerts_off_in_another_studio(alerts):
    Settings().set_alerts(False)
    alerts.run_ended(ended_run(), [])
    assert alerts.count == 0
    # It keeps that choice while the file can't be read
    alerts.settings.path.write_text("{", encoding="utf-8")
    assert alerts.settings.alerts is False


@pytest.mark.parametrize("error", [OSError, ValueError])
def test_a_notification_that_fails_only_logs(alerts, monkeypatch, caplog, error):
    def fail(*text):
        raise error("no desktop")

    monkeypatch.setattr("genesis_forge_studio.alerts.notify", fail)
    alerts.run_ended(ended_run(), [])
    deadline = time.monotonic() + 5
    while "no desktop" not in caplog.text:
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_a_linux_notification(monkeypatch):
    commands = []
    monkeypatch.setattr(notifications.sys, "platform", "linux")
    monkeypatch.setattr(notifications, "_run", commands.append)
    monkeypatch.setattr(notifications.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.delenv("DBUS_SESSION_BUS_ADDRESS", raising=False)
    # A training machine with no desktop
    notifications.notify("Go2 failed", "x")
    assert commands == []
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/bus")
    notifications.notify("-Go2 failed", "No link <foot>")
    assert commands[0][0] == "/bin/notify-send"
    assert commands[0][-3:] == ["--", "-Go2 failed", "No link &lt;foot&gt;"]


@pytest.mark.skipif(sys.platform == "win32", reason="locks a file the way a Mac does")
def test_a_mac_notification(monkeypatch, tmp_path: Path):
    commands = []
    monkeypatch.setattr(notifications.sys, "platform", "darwin")
    monkeypatch.setattr(notifications, "_mac_app", lambda: tmp_path)
    monkeypatch.setattr(notifications, "_run", commands.append)
    notifications.ask_to_notify()
    notifications.notify("Go2 failed", "No link <foot>")
    sent = []
    for command in commands:
        assert command[0] == "/usr/bin/open"
        assert command[-1] == str(tmp_path)
        options = [part for part in command if part.startswith("--env=")]
        sent.append(dict(option[len("--env=") :].split("=", 1) for option in options))
    assert sent == [
        {"GF_ACTION": "ask"},
        {
            "GF_ACTION": "notify",
            "GF_TITLE": "Go2 failed",
            "GF_MESSAGE": "No link <foot>",
        },
    ]
    for name in sent[1]:
        assert f'"{name}"' in notifications.MAC_SCRIPT


@pytest.mark.skipif(sys.platform != "darwin", reason="makes a Mac app")
def test_the_mac_app(monkeypatch, tmp_path: Path):
    studio_app = tmp_path / 'My "Studio".app'
    monkeypatch.setattr(notifications, "mac_window_app", lambda: studio_app)
    commands = []
    run = notifications._run

    def run_without_registering(command, variables=None):
        commands.append(Path(command[0]).name)
        # The Mac would remember an app that this test then deletes
        if command[0] != notifications.MAC_REGISTER:
            run(command, variables)

    monkeypatch.setattr(notifications, "_run", run_without_registering)
    app = notifications._mac_app()
    subprocess.run(["codesign", "--verify", "--strict", str(app)], check=True)
    info = plistlib.loads((app / "Contents" / "Info.plist").read_bytes())
    assert info["CFBundleName"] == "Genesis Forge Studio"
    assert info["CFBundleIdentifier"] == "io.genesisforge.studio.notifications"
    assert commands == ["osacompile", "codesign", "lsregister"]
    # It's kept until something in it changes
    notifications._mac_app()
    assert len(commands) == 3
    monkeypatch.setattr(notifications, "__version__", "99.0.0")
    notifications._mac_app()
    assert len(commands) == 6
    # One that stopped partway is made again
    (app.parent / "made_from.applescript").unlink()
    shutil.rmtree(app / "Contents")
    notifications._mac_app()
    subprocess.run(["codesign", "--verify", "--strict", str(app)], check=True)


@pytest.mark.skipif(
    sys.platform != "win32" or "CI" not in os.environ,
    reason="shows a real notification, and adds the studio to the Windows registry",
)
def test_a_windows_notification():
    import winreg

    notifications.notify("Go2 failed", "No link named <foot> & \"$env:PATH\" 'x'")
    key = rf"Software\Classes\AppUserModelId\{notifications.APP_ID}"
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as opened:
        name, _ = winreg.QueryValueEx(opened, "DisplayName")
    assert name == notifications.APP_TITLE
