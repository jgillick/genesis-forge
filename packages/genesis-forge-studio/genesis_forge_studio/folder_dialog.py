"""
The system's own folder dialog, opened by the server for the page.

A web page can't learn the path of a folder picked in the browser's own dialog, but the studio
runs on the computer its folders are on, so the server opens the dialog instead: Finder's on
macOS, zenity's or kdialog's on Linux, and Tk's on Windows, which is the system's own there, and
anywhere else that has it.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import sys
from pathlib import Path

from .files import NEUTRAL_FOLDER
from .processes import python_env

# The exit code zenity and kdialog use when the person cancels
CANCELLED_EXIT_CODE = 1
# The error number AppleScript prints when the person cancels
APPLESCRIPT_CANCELLED = "(-128)"


class NoFolderDialog(Exception):
    """There's no dialog to open here, like on a machine with no display."""


def _tk_command(title: str, start: Path) -> list[str]:
    # Run Tk in its own process. Tk needs the main thread, and this isn't running on it.
    script = (
        "import sys, tkinter, tkinter.filedialog\n"
        "title, start = sys.argv[1:]\n"
        "root = tkinter.Tk()\n"
        "root.withdraw()\n"
        "root.attributes('-topmost', True)\n"
        "folder = tkinter.filedialog.askdirectory("
        "title=title, initialdir=start, mustexist=False)\n"
        "print(folder or '')\n"
    )
    return [sys.executable, "-c", script, title, str(start)]


def _command(title: str, start: Path) -> tuple[list[str], set[int]]:
    """
    The command that opens the dialog, and the exit codes that mean it was cancelled.

    Raises:
        NoFolderDialog: If there's no display, or no program that can show a dialog.
    """
    if sys.platform == "darwin":
        # Ask the front app, which has the studio's page, to show the dialog, so it opens over it
        script = (
            "on run argv\n"
            "tell application (path to frontmost application as text)\n"
            "return POSIX path of (choose folder with prompt (item 1 of argv)"
            " default location (POSIX file (item 2 of argv)))\n"
            "end tell\n"
            "end run"
        )
        # AppleScript reports Cancel as an error, with the same exit code as any other error.
        # choose_folder tells them apart by APPLESCRIPT_CANCELLED.
        return ["osascript", "-e", script, title, str(start)], set()
    is_linux = sys.platform.startswith("linux")
    if is_linux:
        display = os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
        if not display:
            raise NoFolderDialog("there's no display to open a dialog on")
        zenity = shutil.which("zenity")
        if zenity:
            return [
                "zenity", "--file-selection", "--directory",
                f"--title={title}", f"--filename={start}/",
            ], {CANCELLED_EXIT_CODE}  # fmt: skip
        kdialog = shutil.which("kdialog")
        if kdialog:
            return [
                "kdialog", "--getexistingdirectory", str(start),
                "--title", title,
            ], {CANCELLED_EXIT_CODE}  # fmt: skip
    try:
        import tkinter  # noqa: F401
    except ImportError:
        raise NoFolderDialog("there's no folder dialog on this computer") from None
    return _tk_command(title, start), set()


async def choose_folder(title: str, start: Path) -> Path | None:
    """
    Ask for a folder with the system's dialog, which waits for the person to pick one. The dialog
    closes if the studio quits first.

    Args:
        title: What the dialog asks.
        start: The folder it opens in.

    Returns:
        The folder, or ``None`` if the dialog was cancelled.

    Raises:
        NoFolderDialog: If there's no dialog to open, or it couldn't be opened.
    """
    command, cancelled_codes = _command(title, start)
    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=NEUTRAL_FOLDER,
            env=python_env(),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as error:
        raise NoFolderDialog(f"the folder dialog couldn't open: {error}") from None
    try:
        output, errors = await process.communicate()
    finally:
        # Still open when the studio is quitting, which would wait for it
        if process.returncode is None:
            process.kill()
    problem = errors.decode(errors="replace").strip()
    if process.returncode in cancelled_codes or APPLESCRIPT_CANCELLED in problem:
        return None
    if process.returncode != 0:
        reason = problem or process.returncode
        raise NoFolderDialog(f"the folder dialog couldn't open: {reason}")
    path = output.decode().strip()
    return Path(path) if path else None
