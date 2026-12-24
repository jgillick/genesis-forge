"""``gf-studio shortcut``: adds the studio to the computer's apps, so it opens without a terminal."""

from __future__ import annotations

import os
import platform
import plistlib
import shlex
import subprocess
import sys
from pathlib import Path

from . import __version__
from .files import NEUTRAL_FOLDER

APP_TITLE = "Genesis Forge Studio"
ICONS = Path(__file__).parent / "icons"
# The module that the shortcut runs
LAUNCHER = f"{__package__}.launcher"

# Writes a .lnk file, which only Windows itself can make. The paths come from environment
# variables, so none of their characters mean anything to PowerShell.
WRITE_WINDOWS_SHORTCUT = """
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$path = Join-Path ([Environment]::GetFolderPath('Programs')) "$env:GF_TITLE.lnk"
$shortcut = (New-Object -ComObject WScript.Shell).CreateShortcut($path)
$shortcut.TargetPath = $env:GF_PYTHON
$shortcut.Arguments = "-m $env:GF_LAUNCHER"
$shortcut.WorkingDirectory = $env:GF_FOLDER
$shortcut.IconLocation = $env:GF_ICON
$shortcut.Save()
$path
"""


def add_shortcut() -> Path:
    """
    Add the studio to the apps of the person running this, or update what was added before.

    Returns:
        The app or shortcut.

    Raises:
        OSError: If it couldn't be written.
    """
    if sys.platform == "darwin":
        return _add_mac_app(Path.home() / "Applications")
    if sys.platform == "win32":
        return _add_windows_shortcut()
    data_folder = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return _add_linux_entry(Path(data_folder) / "applications")


def _add_mac_app(folder: Path) -> Path:
    app = folder / f"{APP_TITLE}.app"
    contents = app / "Contents"
    program = contents / "MacOS" / "studio"
    icon = contents / "Resources" / "studio.icns"
    program.parent.mkdir(parents=True, exist_ok=True)
    icon.parent.mkdir(parents=True, exist_ok=True)
    icon.write_bytes((ICONS / "studio.icns").read_bytes())
    # macOS can't tell which processor a script is for, and may run it as an Intel one. A Python
    # that's built for both then can't load the studio's packages, which are only for this one.
    processor = platform.machine()
    program.write_text(
        "#!/bin/sh\n"
        f"cd {shlex.quote(NEUTRAL_FOLDER)}\n"
        f"exec /usr/bin/arch -{processor} {shlex.quote(sys.executable)} -m {LAUNCHER}\n",
        encoding="utf-8",
    )
    program.chmod(0o755)
    info = {
        "CFBundleName": APP_TITLE,
        "CFBundleIdentifier": "io.genesisforge.studio",
        "CFBundleExecutable": program.name,
        "CFBundleIconFile": icon.name,
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": __version__,
        "LSArchitecturePriority": [processor],
        # Without this, macOS stops everything the launcher started as soon as it exits, and
        # that's the studio
        "LSUIElement": True,
    }
    (contents / "Info.plist").write_bytes(plistlib.dumps(info))
    return app


def _add_linux_entry(folder: Path) -> Path:
    def quoted(argument: str) -> str:
        """An argument of a desktop entry's ``Exec``, which has its own rules for quoting."""
        for special in ("\\", '"', "`", "$"):
            argument = argument.replace(special, f"\\{special}")
        # The file's own format then reads each backslash once more
        argument = argument.replace("\\", "\\\\").replace("%", "%%")
        return f'"{argument}"'

    entry = folder / "genesis-forge-studio.desktop"
    folder.mkdir(parents=True, exist_ok=True)
    entry.write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        f"Name={APP_TITLE}\n"
        "Comment=Build, train and watch your robot learn\n"
        f"Exec={quoted(sys.executable)} -m {LAUNCHER}\n"
        f"Path={NEUTRAL_FOLDER}\n"
        f"Icon={ICONS / 'studio.png'}\n"
        "Terminal=false\n"
        "Categories=Development;Science;\n",
        encoding="utf-8",
    )
    return entry


def _add_windows_shortcut() -> Path:
    # pythonw is Python without a console window
    python = Path(sys.executable).with_name("pythonw.exe")
    result = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", WRITE_WINDOWS_SHORTCUT],
        env={
            **os.environ,
            "GF_TITLE": APP_TITLE,
            "GF_PYTHON": str(python),
            "GF_LAUNCHER": LAUNCHER,
            "GF_FOLDER": NEUTRAL_FOLDER,
            "GF_ICON": str(ICONS / "studio.ico"),
        },
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )  # fmt: skip
    if result.returncode != 0:
        raise OSError(result.stderr.strip())
    return Path(result.stdout.strip())
