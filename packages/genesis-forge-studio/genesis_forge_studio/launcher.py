"""
What the studio's shortcut runs. It starts the studio, and exits once the studio answers. The
studio then opens its window, which on a Mac is the same app, run with ``--window``.

There's no terminal to print to, so a problem is shown in a dialog.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path

from .running import StudioNotStarted, StudioRegistry

# Where uv is usually installed. The studio trains code experiments with it, and apps opened
# without a terminal don't get the PATH that a terminal has.
UV_FOLDERS = ("~/.local/bin", "~/.cargo/bin", "/opt/homebrew/bin", "/usr/local/bin")

# Windows's MB_ICONERROR
ERROR_ICON = 0x10


def main() -> None:
    if sys.argv[1:2] == ["--window"]:
        _show_window(sys.argv[2])
        return
    if sys.platform != "win32":
        folders = [str(Path(folder).expanduser()) for folder in UV_FOLDERS]
        os.environ["PATH"] = os.pathsep.join([os.environ.get("PATH", ""), *folders])
    # Whatever goes wrong, nobody would see it without the dialog
    try:
        open_from_shortcut()
    except StudioNotStarted as error:
        problem = str(error)
    except Exception as error:
        problem = f"{type(error).__name__}: {error}"
    else:
        return
    _show_error("Genesis Forge Studio didn't start", problem)
    sys.exit(1)


def open_from_shortcut() -> None:
    """
    Open the studio's window, starting the studio if it isn't running.

    Raises:
        StudioNotStarted: If it doesn't start.
    """
    StudioRegistry().start("shortcut.log", "--from-shortcut")


def _show_window(url: str) -> None:
    # The studio only knows that this app opened, so nobody else would see that it failed
    try:
        from .native_window import show_window

        show_window(url)
    except Exception:
        webbrowser.open(url)
        raise


def _show_error(title: str, message: str) -> None:
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, message, title, ERROR_ICON)
        return
    commands = [
        ["zenity", "--error", "--no-markup", f"--title={title}", f"--text={message}"],
        ["kdialog", "--title", title, "--error", message],
        ["notify-send", title, message],
    ]
    if sys.platform == "darwin":
        script = (
            "on run argv\n"
            "display alert (item 1 of argv) message (item 2 of argv) as critical\n"
            "end run"
        )
        commands = [["osascript", "-e", script, title, message]]
    for command in commands:
        program = shutil.which(command[0])
        if program is not None:
            subprocess.run(command, stdout=subprocess.DEVNULL)
            return
    print(f"{title}\n{message}", file=sys.stderr)


if __name__ == "__main__":
    main()
