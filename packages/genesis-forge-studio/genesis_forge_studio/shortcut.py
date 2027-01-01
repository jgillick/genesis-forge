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
from .settings import Settings

APP_TITLE = "Genesis Forge Studio"
APP_ID = "io.genesisforge.studio"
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


def mac_window_app() -> Path:
    """
    The Mac app to open the studio's window with, which gives the window its name and icon. It's
    the one in the person's apps if that's for this copy of the studio, so there's one icon in the
    Dock. Otherwise, it's one that's kept out of sight.
    """
    installed = _mac_app_in(Path.home() / "Applications")
    try:
        is_ours = _mac_program(installed).read_text(encoding="utf-8") == _mac_script()
    except OSError:
        is_ours = False
    return installed if is_ours else _add_mac_app(Settings.config_folder() / "app")


def _kept_variables() -> dict[str, str]:
    """
    The environment variables that say where the studio keeps its settings. An app doesn't get what
    a shell's profile sets, and would start a second studio with settings of its own.
    """
    names = ("XDG_CONFIG_HOME",)
    return {name: os.environ[name] for name in names if os.environ.get(name)}


def _mac_app_in(folder: Path) -> Path:
    return folder / f"{APP_TITLE}.app"


def _mac_program(app: Path) -> Path:
    return app / "Contents" / "MacOS" / "studio"


def _mac_script() -> str:
    # macOS can't tell which processor a script is for, and may run it as an Intel one. A Python
    # that's built for both then can't load the studio's packages, which are only for this one.
    python = f"/usr/bin/arch -{platform.machine()} {shlex.quote(sys.executable)}"
    exports = "".join(
        f"export {name}={shlex.quote(value)}\n"
        for name, value in _kept_variables().items()
    )
    return (
        f"#!/bin/sh\n{exports}"
        f"cd {shlex.quote(NEUTRAL_FOLDER)}\n"
        f'exec {python} -m {LAUNCHER} "$@"\n'
    )


def _add_mac_app(folder: Path) -> Path:
    app = _mac_app_in(folder)
    contents = app / "Contents"
    program = _mac_program(app)
    icon = contents / "Resources" / "studio.icns"
    program.parent.mkdir(parents=True, exist_ok=True)
    icon.parent.mkdir(parents=True, exist_ok=True)
    icon.write_bytes((ICONS / "studio.icns").read_bytes())
    program.write_text(_mac_script(), encoding="utf-8")
    program.chmod(0o755)
    info = {
        "CFBundleName": APP_TITLE,
        "CFBundleIdentifier": APP_ID,
        "CFBundleExecutable": program.name,
        "CFBundleIconFile": icon.name,
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": __version__,
        "LSArchitecturePriority": [platform.machine()],
        # The page is plain http, which macOS keeps apps from showing otherwise
        "NSAppTransportSecurity": {"NSAllowsArbitraryLoadsInWebContent": True},
        # Without this, macOS stops everything the launcher started as soon as it exits, and
        # that's the studio. The window still gets an icon in the Dock.
        "LSUIElement": True,
    }
    (contents / "Info.plist").write_bytes(plistlib.dumps(info))
    # macOS keeps showing the icon it saw first until the app's own folder changes, and writing
    # over the files inside doesn't change it
    os.utime(app)
    return app


def _add_linux_entry(folder: Path) -> Path:
    def quoted(argument: str) -> str:
        """An argument of a desktop entry's ``Exec``, which has its own rules for quoting."""
        for special in ("\\", '"', "`", "$"):
            argument = argument.replace(special, f"\\{special}")
        # The file's own format then reads each backslash once more
        argument = argument.replace("\\", "\\\\").replace("%", "%%")
        return f'"{argument}"'

    kept = [quoted(f"{name}={value}") for name, value in _kept_variables().items()]
    command = " ".join([*(["env", *kept] if kept else []), quoted(sys.executable)])
    entry = folder / "genesis-forge-studio.desktop"
    folder.mkdir(parents=True, exist_ok=True)
    entry.write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        f"Name={APP_TITLE}\n"
        "Comment=Build, train and watch your robot learn\n"
        f"Exec={command} -m {LAUNCHER}\n"
        f"Path={NEUTRAL_FOLDER}\n"
        f"Icon={ICONS / 'studio.png'}\n"
        "Terminal=false\n"
        "Categories=Development;Science;\n",
        encoding="utf-8",
    )
    return entry


def powershell() -> str:
    """
    The full path of Windows PowerShell. Windows looks for a program's name in the current folder
    first, which can be a workspace that someone else made.
    """
    system = Path(os.environ["SystemRoot"]) / "System32"
    return str(system / "WindowsPowerShell" / "v1.0" / "powershell.exe")


def _add_windows_shortcut() -> Path:
    # pythonw is Python without a console window
    python = Path(sys.executable).with_name("pythonw.exe")
    result = subprocess.run(
        [powershell(), "-NoProfile", "-NonInteractive", "-Command", WRITE_WINDOWS_SHORTCUT],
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
