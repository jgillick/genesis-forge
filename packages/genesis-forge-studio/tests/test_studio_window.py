"""Opening the studio's page in a window or a tab, and closing the window."""

import os
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from genesis_forge_studio import window
from genesis_forge_studio.running import RunningStudio, StudioRegistry
from genesis_forge_studio.settings import Settings


def test_it_falls_back_to_a_browser_window_then_a_tab(monkeypatch):
    tabs = []
    fails = [sys.executable, "-c", "raise SystemExit(1)"]
    works = [sys.executable, "-c", ""]
    monkeypatch.setattr(window.webbrowser, "open", tabs.append)
    monkeypatch.setattr(window, "_open_native_window", lambda url: False)
    monkeypatch.setattr(window, "_app_window_command", lambda url: fails)
    assert window.open_studio("http://a") is False
    assert tabs == ["http://a"]
    monkeypatch.setattr(window, "_app_window_command", lambda url: works)
    assert window.open_studio("http://a") is True
    assert window.open_studio("http://a", in_tab=True) is False
    assert tabs == ["http://a", "http://a"]


def test_the_native_window_comes_first(monkeypatch):
    monkeypatch.setattr(window, "_open_native_window", lambda url: True)
    monkeypatch.setattr(window, "_open_app_window", pytest.fail)
    assert window.open_studio("http://a") is True


def test_the_native_window_needs_pywebview(monkeypatch):
    monkeypatch.setattr(window.importlib.util, "find_spec", lambda name: None)
    assert window._open_native_window("http://a") is False


def test_the_browser_window_on_linux(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(window.sys, "platform", "linux")
    monkeypatch.setattr(window.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(window.Path, "home", lambda: tmp_path)
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert window._app_window_command("http://a") is None

    monkeypatch.setenv("DISPLAY", ":0")
    browser, *options = window._app_window_command("http://a")
    assert browser == "/usr/bin/google-chrome"
    assert "--app=http://a" in options
    # Apart from the person's own browser
    assert f"--user-data-dir={Settings.config_folder() / 'browser'}" in options

    # Where Ubuntu's Chromium can write
    snap_folder = tmp_path / "snap" / "chromium" / "common"
    snap_folder.mkdir(parents=True)
    options = window._app_window_command("http://a")
    assert f"--user-data-dir={snap_folder / 'genesis-forge-studio'}" in options


@pytest.mark.skipif(sys.platform != "win32", reason="looks in the Windows registry")
def test_windows_has_a_browser_for_the_app_window():
    program, *options = window._app_window_command("http://a")
    assert Path(program).is_file()
    assert "--app=http://a" in options


class FakeEvent:
    def __iadd__(self, handler):
        self.handler = handler
        return self


class FakeWindow:
    """Stands in for pywebview's window. ``page_answers`` is what the page's script returns."""

    page_answers = True

    def __init__(self):
        self.events = type("Events", (), {"closing": FakeEvent()})()
        self.destroyed = threading.Event()

    def expose(self, function):
        self.close_from_page = function

    def evaluate_js(self, script):
        return self.page_answers

    def destroy(self):
        self.destroyed.set()


@pytest.fixture
def web_window(monkeypatch) -> FakeWindow:
    webview = pytest.importorskip("webview", reason="Linux uses a browser's window")
    from genesis_forge_studio.native_window import NativeWindow

    fake = FakeWindow()
    monkeypatch.setattr(webview, "create_window", lambda *args, **options: fake)
    fake.native_window = NativeWindow("http://a")
    return fake


def test_the_page_decides_when_the_window_closes(web_window: FakeWindow):
    closing = web_window.events.closing.handler
    assert closing() is False
    web_window.native_window._question.join(5)
    assert not web_window.destroyed.is_set()
    web_window.close_from_page()
    assert web_window.destroyed.is_set()
    assert closing() is True


def test_the_window_closes_when_the_page_didnt_load(web_window: FakeWindow):
    web_window.page_answers = False
    assert web_window.events.closing.handler() is False
    assert web_window.destroyed.wait(5)


def test_the_window_closes_on_the_second_try_when_the_page_is_stuck(
    web_window: FakeWindow, monkeypatch
):
    answers = threading.Event()
    monkeypatch.setattr(web_window, "evaluate_js", lambda script: answers.wait(10))
    closing = web_window.events.closing.handler
    assert closing() is False
    assert closing() is True
    answers.set()


def test_the_window_closes_when_the_page_cant_be_asked(
    web_window: FakeWindow, monkeypatch
):
    from webview.errors import WebViewException

    def fail(script):
        raise WebViewException("the page never loaded")

    monkeypatch.setattr(web_window, "evaluate_js", fail)
    assert web_window.events.closing.handler() is False
    assert web_window.destroyed.wait(5)


def test_the_page_decides_when_it_reloads(web_window: FakeWindow, monkeypatch):
    loaded, scripts = [], []

    def answer(script) -> bool:
        scripts.append(script)
        return True

    monkeypatch.setattr(web_window, "load_url", loaded.append, raising=False)
    monkeypatch.setattr(web_window, "evaluate_js", answer)
    web_window.native_window._reload()
    assert loaded == []
    (script,) = scripts
    assert "window.studioAskToReload()" in script


def test_reloading_a_broken_page_skips_the_saved_copy(
    web_window: FakeWindow, monkeypatch
):
    loaded = []
    monkeypatch.setattr(web_window, "load_url", loaded.append, raising=False)
    web_window.page_answers = False
    web_window.native_window._reload()
    web_window.native_window._reload()
    first, second = loaded
    assert first.startswith("http://a/?") and first != second


@pytest.mark.skipif(sys.platform != "win32", reason="opens a real window")
def test_a_page_can_close_its_window():
    requests = []

    class Page(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(
                b"<script>addEventListener('pywebviewready', async () => {"
                b"await fetch('/ready'); pywebview.api.close(); })</script>"
            )

    server = HTTPServer(("127.0.0.1", 0), Page)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    command = [sys.executable, "-m", "genesis_forge_studio.native_window", url]
    result = subprocess.run(command, timeout=60, capture_output=True, text=True)
    server.shutdown()
    assert result.returncode == 0, result.stderr
    assert "/ready" in requests


@pytest.mark.skipif(
    sys.platform != "darwin", reason="a Mac shows one window per studio"
)
def test_a_studio_has_one_window_on_a_mac(web_window: FakeWindow, monkeypatch):
    from genesis_forge_studio import native_window

    studio = RunningStudio("http://a", None, False, False, 12)
    file = StudioRegistry.default_folder() / "12.window"
    shown = []
    monkeypatch.setattr(
        native_window.NativeWindow, "show", lambda self: shown.append(file.read_text())
    )
    # This process isn't the studio's window, like another program that got its process id
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(str(os.getpid()))
    native_window._show_only_window("http://a", studio)
    assert shown == [str(os.getpid())]
    assert not file.exists()

    monkeypatch.setattr(native_window, "_bring_to_front", lambda file: True)
    native_window._show_only_window("http://a", studio)
    assert len(shown) == 1


def test_a_window_that_cant_open_lets_its_process_end(
    web_window: FakeWindow, monkeypatch
):
    from genesis_forge_studio import native_window

    started = []

    def fail(function=None, **options):
        started.append(function)
        raise RuntimeError("no display")

    monkeypatch.setattr(native_window.webview, "start", fail)
    monkeypatch.setattr(native_window.RunningStudio, "at", lambda url: None)
    monkeypatch.setattr(web_window.native_window, "_prepare_windows", lambda: None)
    monkeypatch.setattr(web_window.events, "before_show", FakeEvent(), raising=False)
    threads = set(threading.enumerate())
    with pytest.raises(RuntimeError):
        web_window.native_window.show()
    # pywebview would run a function of its own in a thread that keeps the process open
    assert started == [None]
    assert all(thread.daemon for thread in set(threading.enumerate()) - threads)


def test_each_alert_asks_for_attention_once(web_window: FakeWindow, monkeypatch):
    from genesis_forge_studio import native_window

    # The window can open after an alert, and the studio can take a while to answer
    counts = iter([1, None, 1, 2, 2, 4])
    asked_at = []

    def next_studio(url):
        count = next(counts)
        checked.append(count)
        if count is None:
            return None
        return RunningStudio(url, None, False, False, 1, alert_count=count)

    checked = []
    window_ = web_window.native_window
    monkeypatch.setattr(native_window.RunningStudio, "at", next_studio)
    monkeypatch.setattr(native_window.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(
        window_, "_ask_for_attention", lambda: asked_at.append(checked[-1])
    )
    with pytest.raises(StopIteration):
        window_._watch_alerts()
    assert asked_at == [2, 4]


@pytest.mark.skipif(sys.platform != "darwin", reason="uses the Mac's Dock")
def test_the_dock_icon_bounces(web_window: FakeWindow, monkeypatch):
    import AppKit
    from PyObjCTools import AppHelper

    requests = []

    class FakeApp:
        requestUserAttention_ = staticmethod(requests.append)

    monkeypatch.setattr(AppKit, "NSApp", FakeApp)
    monkeypatch.setattr(AppHelper, "callAfter", lambda function: function())
    web_window.native_window._ask_for_attention()
    assert requests == [AppKit.NSInformationalRequest]


@pytest.mark.skipif(sys.platform != "win32", reason="uses the Windows taskbar")
def test_the_taskbar_flashes(web_window: FakeWindow):
    # Windows ignores a window that doesn't exist, so this only checks that the call is right
    handle = SimpleNamespace(ToInt64=lambda: 0)
    web_window.native = SimpleNamespace(Handle=handle)
    web_window.native_window._ask_for_attention()


def test_the_window_starts_in_the_pages_background():
    """The two places that hold the color before the styles load have to match the styles."""
    pytest.importorskip("webview", reason="Linux uses a browser's window")
    from genesis_forge_studio.native_window import DARK_BACKGROUND, LIGHT_BACKGROUND

    frontend = Path(__file__).parents[1] / "frontend"
    styles = (frontend / "src/styles/base.css").read_text(encoding="utf-8")
    page = (frontend / "index.html").read_text(encoding="utf-8")
    colors = [LIGHT_BACKGROUND, DARK_BACKGROUND]
    assert re.findall(r"--bg: (#\w+);", styles) == colors
    assert re.findall(r"background: (#\w+);", page) == colors
