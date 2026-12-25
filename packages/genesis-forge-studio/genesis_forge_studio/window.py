"""Opening the studio's page, in a window of its own when there's a browser that can do that."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path

from .processes import detached_options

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


def open_studio(url: str, in_tab: bool = False) -> bool:
    """
    Show the studio in an app window, or in a tab of the default browser if that isn't possible.

    Args:
        url: The studio's address.
        in_tab: Use a tab even if an app window is possible.

    Returns:
        Whether it opened in an app window.
    """
    command = None if in_tab else _app_window_command(url)
    has_window = command is not None and _starts(command)
    if not has_window:
        webbrowser.open(url)
    return has_window


def _app_window_command(url: str) -> list[str] | None:
    """The command that opens an app window, or None if no browser here can."""
    app_option = f"--app={url}"
    if sys.platform == "darwin":
        for name in MAC_APPS:
            for folder in (Path("/Applications"), Path.home() / "Applications"):
                app = folder / f"{name}.app"
                is_installed = app.is_dir()
                if is_installed:
                    # -n passes the option on even when the browser is already open
                    return ["open", "-n", "-a", str(app), "--args", app_option]
        return None
    if sys.platform == "win32":
        for name in WINDOWS_PROGRAMS:
            program = _windows_program(name)
            if program is not None:
                return [program, app_option]
        return None
    has_display = os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    if not has_display:
        return None
    for name in LINUX_COMMANDS:
        browser = shutil.which(name)
        if browser:
            return [browser, app_option]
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


def _starts(command: list[str]) -> bool:
    """Run a command that opens a window. Returns False if it fails right away."""
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            # Ctrl+C in the studio's terminal would also close the browser otherwise
            **detached_options(),
        )
    except OSError:
        return False
    try:
        return process.wait(START_FAILURE_SEC) == 0
    except subprocess.TimeoutExpired:
        return True
