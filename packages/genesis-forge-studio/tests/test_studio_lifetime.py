"""When the studio quits by itself, and finding the one that's running."""

import asyncio
import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from genesis_forge_studio import lifetime as lifetime_module
from genesis_forge_studio import running, window
from genesis_forge_studio.lifetime import (
    GONE_SEC,
    IDLE_QUIT_SEC,
    RELOAD_SEC,
    Lifetime,
)
from genesis_forge_studio.running import APP_NAME, RunningStudio, StudioRegistry
from genesis_forge_studio.server import create_app
from genesis_forge_studio.workspace import Workspace


class Clock:
    now = 1000.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(lifetime_module, "time", clock)
    return clock


class Runs:
    active = False


@pytest.fixture
def runs() -> Runs:
    return Runs()


@pytest.fixture
def lifetime(clock: Clock, runs: Runs) -> Lifetime:
    """A studio in an app window."""
    lifetime = Lifetime(lambda: runs.active)
    lifetime.quits_by_itself = True
    return lifetime


def test_it_quits_after_its_window_closes(lifetime: Lifetime, clock: Clock):
    lifetime.page_seen("a", False)
    assert not lifetime._should_quit()
    lifetime.page_closed("a", warned=False)
    assert not lifetime._should_quit()
    clock.now += RELOAD_SEC
    assert lifetime._should_quit()


def test_reloading_the_page_doesnt_quit(lifetime: Lifetime, clock: Clock):
    lifetime.page_seen("a", False)
    lifetime.page_closed("a", warned=True)
    # Sent before the page closed, and arriving after
    lifetime.page_seen("a", False)
    assert not lifetime._pages
    lifetime.page_seen("b", False)
    clock.now += RELOAD_SEC
    assert not lifetime._should_quit()


def test_closing_one_of_two_windows_doesnt_quit(lifetime: Lifetime, clock, runs):
    runs.active = True
    lifetime.page_seen("a", False)
    assert lifetime.closing_stops_training()
    lifetime.page_seen("b", False)
    assert not lifetime.closing_stops_training()
    lifetime.page_closed("a", warned=False)
    clock.now += RELOAD_SEC
    assert not lifetime._should_quit()


def test_a_run_is_only_stopped_after_a_warning(lifetime: Lifetime, clock, runs):
    runs.active = True
    lifetime.page_seen("a", False)
    lifetime.page_closed("a", warned=False)
    clock.now += IDLE_QUIT_SEC
    assert not lifetime._should_quit()

    lifetime.page_seen("b", False)
    lifetime.page_closed("b", warned=True)
    clock.now += RELOAD_SEC
    assert lifetime._should_quit()


def test_a_crashed_window_doesnt_stop_a_run(lifetime: Lifetime, clock, runs):
    runs.active = True
    lifetime.page_seen("a", False)
    clock.now += GONE_SEC + IDLE_QUIT_SEC
    assert not lifetime._should_quit()
    # Once the run ends, there's nothing to stay open for
    runs.active = False
    clock.now += IDLE_QUIT_SEC
    assert lifetime._should_quit()


def test_an_assistant_keeps_it_open(lifetime: Lifetime, clock, runs):
    runs.active = True
    lifetime.page_seen("a", False)
    lifetime.assistant_seen("claude")
    assert not lifetime.closing_stops_training()
    lifetime.page_closed("a", warned=False)
    clock.now += RELOAD_SEC
    assert not lifetime._should_quit()

    runs.active = False
    lifetime.assistant_left("claude")
    assert not lifetime._should_quit()
    clock.now += IDLE_QUIT_SEC
    assert lifetime._should_quit()


def test_in_a_browser_tab_it_never_quits_by_itself(lifetime: Lifetime, clock, runs):
    lifetime.quits_by_itself = False
    runs.active = True
    lifetime.page_seen("a", False)
    assert not lifetime.closing_stops_training()
    lifetime.page_closed("a", warned=False)
    runs.active = False
    clock.now += IDLE_QUIT_SEC * 2
    assert not lifetime._should_quit()


def watch(lifetime: Lifetime) -> list[bool]:
    """Run the watcher until it quits the studio. Returns whether it did."""
    quits = []
    lifetime.on_quit = lambda: quits.append(True)
    asyncio.run(asyncio.wait_for(lifetime.watch(), 5))
    return quits


def test_waking_from_sleep_isnt_time_without_a_window(lifetime: Lifetime, clock):
    lifetime.page_seen("a", False)
    clock.now += IDLE_QUIT_SEC * 10
    lifetime._skip_sleep()
    assert not lifetime._should_quit()
    # The window still counts as open, so closing it is what quits
    lifetime.page_closed("a", warned=False)
    clock.now += RELOAD_SEC
    lifetime._skip_sleep()
    assert lifetime._should_quit()


def test_sleep_just_after_the_window_closes(lifetime: Lifetime, clock):
    lifetime.page_seen("a", False)
    lifetime.page_closed("a", warned=False)
    clock.now += IDLE_QUIT_SEC
    lifetime._skip_sleep()
    assert not lifetime._should_quit()
    clock.now += RELOAD_SEC
    assert lifetime._should_quit()


def test_the_watcher_quits_the_studio(lifetime: Lifetime, clock, monkeypatch):
    monkeypatch.setattr(lifetime_module, "WATCH_INTERVAL_SEC", 0)
    lifetime.page_seen("a", False)
    lifetime.page_closed("a", warned=False)
    # Shorter than what counts as sleep
    clock.now += RELOAD_SEC
    assert watch(lifetime) == [True]


def test_a_page_about_to_open_stops_it_quitting(lifetime: Lifetime, clock):
    lifetime.page_seen("a", False)
    lifetime.page_closed("a", warned=False)
    lifetime.page_opening(stays_open=False)
    clock.now += RELOAD_SEC
    assert not lifetime._should_quit()
    assert lifetime.quits_by_itself


def test_opening_it_in_a_tab_keeps_it_running(lifetime: Lifetime, clock):
    lifetime.page_opening(stays_open=True)
    clock.now += IDLE_QUIT_SEC * 2
    assert not lifetime._should_quit()


def test_a_studio_thats_quitting_opens_no_page(workspace: Workspace):
    app = create_app(workspace)
    with TestClient(app, base_url="http://localhost") as client:
        body = {"stays_open": True}
        assert client.post("/api/app/opening", json=body).status_code == 200
        app.state.studio.closing = True
        assert client.post("/api/app/opening", json=body).status_code == 409
        app.state.studio.closing = False


def test_what_the_page_and_other_commands_are_told(workspace: Workspace):
    app = create_app(workspace)
    quits = []
    app.state.studio.lifetime.on_quit = lambda: quits.append(True)
    with TestClient(app, base_url="http://localhost") as client:
        status = client.post("/api/app/pages/a", json={"unsaved_edits": True}).json()
        assert status == {
            "training": False,
            "closing_stops_training": False,
            "others_have_edits": False,
        }
        other = client.post("/api/app/pages/b", json={"unsaved_edits": False}).json()
        assert other["others_have_edits"] is True
        assert client.get("/api/app").json() == {
            "app": APP_NAME,
            "process_id": os.getpid(),
            "workspace": str(workspace.root),
            "training": False,
            "unsaved_edits": True,
        }
        client.post("/api/app/pages/a/closed", json={"warned": False})
        assert client.get("/api/app").json()["unsaved_edits"] is False
        client.post("/api/app/quit")
        assert quits == [True]


@pytest.fixture
def answering(monkeypatch) -> dict[str, RunningStudio]:
    """The studios that answer, by address."""
    studios: dict[str, RunningStudio] = {}
    monkeypatch.setattr(RunningStudio, "at", staticmethod(studios.get))
    return studios


def test_theres_one_main_studio(answering, tmp_path: Path):
    first, second = StudioRegistry(folder=tmp_path), StudioRegistry(folder=tmp_path)
    assert first.become_main() is None
    first.add("http://127.0.0.1:1")
    answering["http://127.0.0.1:1"] = RunningStudio(
        "http://127.0.0.1:1", None, False, False, os.getpid()
    )
    assert second.become_main() == answering["http://127.0.0.1:1"]
    first.remove()
    assert second.main() is None
    assert second.become_main() is None
    second.remove()


def test_a_main_studio_that_doesnt_answer(answering, tmp_path: Path, monkeypatch):
    monkeypatch.setattr(running, "START_TIMEOUT_SEC", 0)
    first = StudioRegistry(folder=tmp_path)
    first.become_main()
    with pytest.raises(running.StudioNotAnswering):
        StudioRegistry(folder=tmp_path).become_main()
    first.remove()


def test_another_studio_on_the_main_ones_old_port(answering, tmp_path: Path):
    crashed = StudioRegistry(folder=tmp_path)
    crashed.add("http://127.0.0.1:1")
    answering["http://127.0.0.1:1"] = RunningStudio(
        "http://127.0.0.1:1", None, False, False, os.getpid() + 1
    )
    assert StudioRegistry(folder=tmp_path).main() is None


def test_joining_a_studio_keeps_the_log_its_writing(tmp_path: Path, monkeypatch):
    registry = StudioRegistry(folder=tmp_path)
    monkeypatch.setenv("PATH", "")
    with pytest.raises(running.StudioNotStarted):
        registry.start("shortcut.log", "--no-such")
    log = next(tmp_path.rglob("shortcut.log"))
    log.write_text("what the running studio wrote")
    studio = RunningStudio("http://127.0.0.1:1", None, False, False, 1)
    monkeypatch.setattr(StudioRegistry, "main", lambda self: studio)
    assert registry.start("shortcut.log", "--no-such") == studio
    assert log.read_text().startswith("what the running studio wrote")


def test_a_separate_studio_is_found_by_its_workspace(answering, tmp_path: Path):
    separate = StudioRegistry(separate=True, folder=tmp_path / "running")
    separate.add("http://127.0.0.1:2")
    studio = RunningStudio(
        "http://127.0.0.1:2", str(tmp_path.resolve()), False, False, os.getpid()
    )
    answering[studio.url] = studio
    registry = StudioRegistry(folder=tmp_path / "running")
    assert registry.main() is None
    assert registry.with_workspace(tmp_path) == studio
    assert registry.with_workspace(tmp_path / "other") is None


def test_it_falls_back_to_a_tab(monkeypatch):
    tabs = []
    fails = [sys.executable, "-c", "raise SystemExit(1)"]
    works = [sys.executable, "-c", ""]
    monkeypatch.setattr(window.webbrowser, "open", tabs.append)
    monkeypatch.setattr(window, "_app_window_command", lambda url: fails)
    assert window.open_studio("http://a") is False
    assert tabs == ["http://a"]
    monkeypatch.setattr(window, "_app_window_command", lambda url: works)
    assert window.open_studio("http://a") is True
    assert window.open_studio("http://a", in_tab=True) is False
    assert tabs == ["http://a", "http://a"]


def test_the_app_window_needs_a_display_on_linux(monkeypatch):
    monkeypatch.setattr(window.sys, "platform", "linux")
    monkeypatch.setattr(window.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert window._app_window_command("http://a") is None
    monkeypatch.setenv("DISPLAY", ":0")
    assert window._app_window_command("http://a") == [
        "/usr/bin/google-chrome",
        "--app=http://a",
    ]


@pytest.mark.skipif(sys.platform != "win32", reason="looks in the Windows registry")
def test_windows_has_a_browser_for_the_app_window():
    program, option = window._app_window_command("http://a")
    assert Path(program).is_file()
    assert option == "--app=http://a"
