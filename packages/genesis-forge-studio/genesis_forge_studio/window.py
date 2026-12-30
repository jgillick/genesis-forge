"""Opening the studio's page, in a window of its own if that's possible."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path

from .files import NEUTRAL_FOLDER
from .processes import detached_options
from .settings import Settings
from .shortcut import mac_window_app

if sys.platform == "win32":
    import winreg

# Browsers built on Chromium, which can show a page in a window with no tabs or address bar.
# In the order to look for them.
MAC_APPS = ("Google Chrome", "Chromium", "Microsoft Edge", "Brave Browser")
LINUX_COMMANDS = (
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
    "microsoft-edge",
    "brave-browser",
)
# Edge comes with Windows
WINDOWS_PROGRAMS = ("chrome.exe", "msedge.exe", "brave.exe")
# Where the Windows registry says where programs are
WINDOWS_APP_PATHS = r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths"
# How long to watch for the browser failing to start. A browser that works either stays open, or
# hands the window to the copy that's already running and exits.
START_FAILURE_SEC = 3
# The same for the native window on Windows, which takes longer to find out what's missing
NATIVE_START_FAILURE_SEC = 10


def open_studio(url: str, in_tab: bool = False) -> bool:
    """
    Show the studio in an app window, or in a tab of the default browser if that isn't possible.

    Args:
        url: The studio's address.
        in_tab: Use a tab even if an app window is possible.

    Returns:
        Whether it opened in an app window.
    """
    has_window = not in_tab and (_open_native_window(url) or _open_app_window(url))
    if not has_window:
        webbrowser.open(url)
    return has_window


def _open_native_window(url: str) -> bool:
    """Open a window that needs no browser. Returns False if this system can't."""
    # It isn't installed on Linux, which has no web view of its own. It would need the system's
    # WebKitGTK, or Qt's copy of Chromium, which is over 100 MB.
    is_installed = importlib.util.find_spec("webview") is not None
    if not is_installed:
        return False
    if sys.platform == "darwin":
        try:
            app = mac_window_app()
        except OSError:
            return False
        # -n because the shortcut that started the studio can be this same app, still running
        return _starts(["open", "-n", str(app), "--args", "--window", url])
    if sys.platform == "win32":
        # pythonw is Python without a console window
        python = str(Path(sys.executable).with_name("pythonw.exe"))
        command = [python, "-m", f"{__package__}.native_window", url]
        return _starts(command, NATIVE_START_FAILURE_SEC)
    return False


def _open_app_window(url: str) -> bool:
    """Open a browser window with no tabs. Returns False if no browser here can."""
    command = _app_window_command(url)
    return command is not None and _starts(command)


def _browser_options(url: str) -> list[str]:
    """
    Options for a browser to show only the studio's page. With a profile of its own, it's separate
    from the person's browser, so quitting that doesn't close the studio.
    """
    profile = Settings.config_folder() / "browser"
    snap_folder = Path.home() / "snap" / "chromium" / "common"
    if snap_folder.is_dir():
        # Ubuntu's Chromium can't write to hidden folders
        profile = snap_folder / "genesis-forge-studio"
    return [
        f"--app={url}",
        f"--user-data-dir={profile}",
        "--no-first-run",
        "--no-default-browser-check",
    ]


def _app_window_command(url: str) -> list[str] | None:
    """The command that opens an app window, or None if no browser here can."""
    options = _browser_options(url)
    if sys.platform == "darwin":
        for name in MAC_APPS:
            for folder in (Path("/Applications"), Path.home() / "Applications"):
                app = folder / f"{name}.app"
                is_installed = app.is_dir()
                if is_installed:
                    # -n passes the option on even when the browser is already open
                    return ["open", "-n", "-a", str(app), "--args", *options]
        return None
    if sys.platform == "win32":
        for name in WINDOWS_PROGRAMS:
            program = _windows_program(name)
            if program is not None:
                return [program, *options]
        return None
    has_display = os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    if not has_display:
        return None
    for name in LINUX_COMMANDS:
        browser = shutil.which(name)
        if browser:
            return [browser, *options]
    return None


def _windows_program(name: str) -> str | None:
    """Where a program is installed, for this user or for everyone, or None if it isn't."""
    if sys.platform != "win32":
        return None
    for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            path = winreg.QueryValue(root, rf"{WINDOWS_APP_PATHS}\{name}").strip('"')
        except OSError:
            continue
        is_installed = Path(path).is_file()
        if is_installed:
            return path
    return None


def _starts(command: list[str], failure_sec: float = START_FAILURE_SEC) -> bool:
    """Run a command that opens a window. Returns False if it fails right away."""
    try:
        process = subprocess.Popen(
            command,
            cwd=NEUTRAL_FOLDER,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            # Ctrl+C in the studio's terminal would also close the browser otherwise
            **detached_options(),
        )
    except OSError:
        return False
    try:
        return process.wait(failure_sec) == 0
    except subprocess.TimeoutExpired:
        return True
