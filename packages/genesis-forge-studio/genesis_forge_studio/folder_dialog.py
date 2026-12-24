"""
The system's own folder dialog, opened by the server for the browser.

A web page can't learn the path of a folder picked in the browser's own dialog, but the studio
runs on the computer its folders are on, so the server opens the dialog instead: Finder's on
macOS, zenity's or kdialog's on Linux, and Tk's anywhere else that has it.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from .files import NEUTRAL_FOLDER


class NoFolderDialog(Exception):
    """There's no dialog to open here, like on a machine with no display."""


def _tk_command(title: str, start: Path) -> list[str]:
    # Run Tk in its own process. Tk needs the main thread, and this isn't running on it.
    script = (
        "import sys, tkinter, tkinter.filedialog as d\n"
        "root = tkinter.Tk(); root.withdraw(); root.attributes('-topmost', True)\n"
        "print(d.askdirectory(title=sys.argv[1], initialdir=sys.argv[2], mustexist=False) or '')\n"
    )
    return [sys.executable, "-c", script, title, str(start)]


def _command(title: str, start: Path) -> tuple[list[str], set[int]]:
    """The command that opens the dialog, and the exit codes that mean it was cancelled."""
    if sys.platform == "darwin":
        # Ask the front app (the browser) to show the dialog, so it opens over the browser
        script = (
            "on run argv\n"
            "tell application (path to frontmost application as text)\n"
            "return POSIX path of (choose folder with prompt (item 1 of argv)"
            " default location (POSIX file (item 2 of argv)))\n"
            "end tell\n"
            "end run"
        )
        # AppleScript reports Cancel as an error. Its error number tells it apart from real errors.
        return ["osascript", "-e", script, title, str(start)], set()
    if sys.platform.startswith("linux"):
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            raise NoFolderDialog("there's no display to open a dialog on")
        if shutil.which("zenity"):
            return [
                "zenity", "--file-selection", "--directory",
                f"--title={title}", f"--filename={start}/",
            ], {1}  # fmt: skip
        if shutil.which("kdialog"):
            return [
                "kdialog",
                "--getexistingdirectory",
                str(start),
                "--title",
                title,
            ], {1}
    try:
        import tkinter  # noqa: F401
    except ImportError:
        raise NoFolderDialog("there's no folder dialog on this computer") from None
    return _tk_command(title, start), set()


def choose_folder(title: str, start: Path) -> Path | None:
    """
    Ask for a folder with the system's dialog, which waits for the person to pick one.

    Args:
        title: What the dialog asks.
        start: The folder it opens in.

    Returns:
        The folder, or ``None`` if the dialog was cancelled.

    Raises:
        NoFolderDialog: If there's no dialog to open, or it couldn't be opened.
    """
    command, cancelled = _command(title, start)
    try:
        result = subprocess.run(
            command, cwd=NEUTRAL_FOLDER, capture_output=True, text=True
        )
    except OSError as e:
        raise NoFolderDialog(f"the folder dialog couldn't open: {e}") from None
    if result.returncode in cancelled or "(-128)" in result.stderr:
        return None
    if result.returncode != 0:
        raise NoFolderDialog(
            f"the folder dialog couldn't open: {result.stderr.strip() or result.returncode}"
        )
    path = result.stdout.strip()
    return Path(path) if path else None
