"""Adding the studio to the computer's apps, and what the shortcut runs."""

import os
import platform
import plistlib
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from genesis_forge_studio import launcher, shortcut
from genesis_forge_studio.running import StudioNotStarted, StudioRegistry
from genesis_forge_studio.settings import Settings


@pytest.mark.skipif(sys.platform != "darwin", reason="runs a Mac app's program")
def test_the_mac_app_runs_the_launcher(tmp_path: Path, monkeypatch):
    # Stands in for Python, in a folder whose name a shell would trip on
    python = tmp_path / "it's a $HOME" / "python"
    python.parent.mkdir()
    python.write_text('#!/bin/sh\necho "$@"\n')
    python.chmod(0o755)
    monkeypatch.setattr(shortcut.sys, "executable", str(python))

    # Adding it again updates it
    for _ in range(2):
        app = shortcut._add_mac_app(tmp_path / "Applications")
    info = plistlib.loads((app / "Contents" / "Info.plist").read_bytes())
    # Or macOS would stop the studio when the launcher exits
    assert info["LSUIElement"] is True
    assert (app / "Contents" / "Resources" / info["CFBundleIconFile"]).is_file()
    program = app / "Contents" / "MacOS" / info["CFBundleExecutable"]
    window = ["--window", "http://a"]
    for arguments in ([], window):
        output = subprocess.run(
            [program, *arguments], capture_output=True, text=True, check=True
        )
        launched = ["-m", "genesis_forge_studio.launcher", *arguments]
        assert shlex.split(output.stdout) == launched


def test_the_mac_window_uses_the_app_that_was_added(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(shortcut.Path, "home", lambda: tmp_path)
    hidden = shortcut.mac_window_app()
    assert Settings.config_folder() in hidden.parents
    added = shortcut._add_mac_app(tmp_path / "Applications")
    assert shortcut.mac_window_app() == added
    # An app for another copy of the studio would open that one's window
    monkeypatch.setattr(shortcut.sys, "executable", "/another/python")
    assert shortcut.mac_window_app() == hidden


def test_updating_the_mac_app_refreshes_its_icon(tmp_path: Path):
    app = shortcut._add_mac_app(tmp_path)
    os.utime(app, (0, 0))
    shortcut._add_mac_app(tmp_path)
    # macOS shows the old icon until the app's folder changes
    assert app.stat().st_mtime > 0


def test_the_linux_entry_quotes_the_path(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(shortcut.sys, "executable", "/opt/50% $new/python")
    monkeypatch.delenv("XDG_CONFIG_HOME")
    entry = shortcut._add_linux_entry(tmp_path)
    lines = entry.read_text(encoding="utf-8").splitlines()
    launched = "-m genesis_forge_studio.launcher"
    assert f'Exec="/opt/50%% \\\\$new/python" {launched}' in lines
    icon = next(line for line in lines if line.startswith("Icon="))
    assert Path(icon.removeprefix("Icon=")).is_file()


@pytest.mark.skipif(sys.platform != "darwin", reason="runs a Mac app's program")
def test_the_mac_app_runs_python_for_this_processor(tmp_path: Path, monkeypatch):
    # Stands in for a Python that's built for both processors
    python = tmp_path / "python"
    python.write_text("#!/bin/sh\nuname -m\n")
    python.chmod(0o755)
    monkeypatch.setattr(shortcut.sys, "executable", str(python))
    app = shortcut._add_mac_app(tmp_path)
    info = plistlib.loads((app / "Contents" / "Info.plist").read_bytes())
    assert info["LSArchitecturePriority"] == [platform.machine()]

    program = app / "Contents" / "MacOS" / info["CFBundleExecutable"]
    as_intel = ["/usr/bin/arch", "-x86_64", "/bin/sh"]
    if subprocess.run([*as_intel, "-c", "true"], capture_output=True).returncode != 0:
        pytest.skip("needs Rosetta")
    output = subprocess.run(
        [*as_intel, program], capture_output=True, text=True, check=True
    )
    assert output.stdout.strip() == platform.machine()


@pytest.mark.skipif(sys.platform != "win32", reason="makes a Windows shortcut")
def test_the_start_menu_shortcut(monkeypatch):
    # A name of the test's own, so it doesn't replace a real one
    monkeypatch.setattr(shortcut, "APP_TITLE", "Genesis Forge Studio test")
    path = shortcut.add_shortcut()
    try:
        assert path.name == "Genesis Forge Studio test.lnk"
        assert path.is_file()
    finally:
        path.unlink()


def test_a_studio_that_doesnt_start_is_shown_in_a_dialog(monkeypatch):
    def fail(self, *args):
        raise StudioNotStarted("why it failed")

    shown = []
    monkeypatch.setattr(StudioRegistry, "start", fail)
    monkeypatch.setattr(launcher, "_show_error", lambda *args: shown.append(args))
    monkeypatch.setenv("PATH", "")
    with pytest.raises(SystemExit) as exited:
        launcher.main()
    assert exited.value.code == 1
    assert shown == [("Genesis Forge Studio didn't start", "why it failed")]


def test_any_other_failure_is_shown_too(monkeypatch):
    def fail(self, *args):
        raise PermissionError("no access to the log")

    shown = []
    monkeypatch.setattr(StudioRegistry, "start", fail)
    monkeypatch.setattr(launcher, "_show_error", lambda *args: shown.append(args))
    with pytest.raises(SystemExit):
        launcher.main()
    assert "no access to the log" in shown[0][1]


def test_starting_says_why_it_failed(tmp_path: Path):
    with pytest.raises(StudioNotStarted, match="unrecognized arguments: --no-such"):
        StudioRegistry(folder=tmp_path).start("test.log", "--no-such")


def test_a_window_that_fails_opens_the_browser(monkeypatch):
    tabs = []
    monkeypatch.setattr(launcher.webbrowser, "open", tabs.append)
    # Importing it then fails
    monkeypatch.setitem(sys.modules, "genesis_forge_studio.native_window", None)
    monkeypatch.setattr("sys.argv", ["launcher", "--window", "http://a"])
    with pytest.raises(ImportError):
        launcher.main()
    assert tabs == ["http://a"]


@pytest.mark.skipif(sys.platform == "win32", reason="runs a shell script")
def test_the_app_finds_settings_that_were_moved(tmp_path: Path, monkeypatch):
    moved = tmp_path / "it's $moved"
    python = tmp_path / "python"
    python.write_text('#!/bin/sh\necho "$XDG_CONFIG_HOME"\n')
    python.chmod(0o755)
    monkeypatch.setattr(shortcut.sys, "executable", str(python))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(moved))
    script = shortcut._mac_script()
    entry = shortcut._add_linux_entry(tmp_path).read_text(encoding="utf-8")
    # Apps don't get what the shell sets
    monkeypatch.delenv("XDG_CONFIG_HOME")
    if sys.platform == "darwin":
        output = subprocess.run(
            ["/bin/sh", "-c", script], capture_output=True, text=True, check=True
        )
        assert output.stdout.strip() == str(moved)
    assert f'Exec=env "XDG_CONFIG_HOME={tmp_path}/it\'s \\\\$moved" ' in entry
