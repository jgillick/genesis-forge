"""Showing a notification with the system's own calls."""

from __future__ import annotations

import html
import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

from . import __version__
from .files import NEUTRAL_FOLDER, FileLock
from .processes import detached_options
from .settings import Settings
from .shortcut import APP_ID, APP_TITLE, ICONS, mac_window_app, powershell

# Long enough for a computer that's busy training
TIMEOUT_SEC = 60

# macOS only takes notifications from a signed app, and shows that app's name and icon. This is the
# program of a small one that the studio makes. Clicking a notification opens the app again, with
# none of the variables, which then opens the studio.
MAC_SCRIPT = """
use framework "Foundation"
use framework "UserNotifications"
use scripting additions

on run
	set variables to current application's NSProcessInfo's processInfo()'s environment()
	set theAction to variables's objectForKey:"GF_ACTION"
	if theAction is missing value then
		do shell script "/usr/bin/open -n " & quoted form of "{studio_app}"
		return
	end if
	set theCenter to current application's UNUserNotificationCenter's currentNotificationCenter()
	-- 6 is sounds and alerts. It only asks the person if they haven't answered before.
	theCenter's requestAuthorizationWithOptions:6 completionHandler:(missing value)
	if (theAction as text) is "ask" then
		-- Stay open while the person decides
		delay 30
		return
	end if
	set theContent to current application's UNMutableNotificationContent's alloc()'s init()
	theContent's setTitle:(variables's objectForKey:"GF_TITLE")
	theContent's setBody:(variables's objectForKey:"GF_MESSAGE")
	theContent's setSound:(current application's UNNotificationSound's defaultSound())
	set theId to current application's NSUUID's UUID()'s UUIDString()
	set theRequest to current application's UNNotificationRequest's requestWithIdentifier:theId |content|:theContent trigger:(missing value)
	theCenter's addNotificationRequest:theRequest withCompletionHandler:(missing value)
	-- It's sent in the background, which stops when the app does
	delay 2
end run
"""
# macOS refuses notifications from an app it hasn't registered
MAC_REGISTER = (
    "/System/Library/Frameworks/CoreServices.framework/Frameworks/"
    "LaunchServices.framework/Support/lsregister"
)

# The registry key gives the notification its name and icon. The text comes from environment
# variables, so none of its characters mean anything to PowerShell.
WINDOWS_SCRIPT = """
$ErrorActionPreference = 'Stop'
$key = "HKCU:\\Software\\Classes\\AppUserModelId\\$env:GF_APP_ID"
New-Item -Path $key -Force | Out-Null
Set-ItemProperty -Path $key -Name DisplayName -Value $env:GF_APP_TITLE
Set-ItemProperty -Path $key -Name IconUri -Value $env:GF_ICON
[void][Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime]
$template = [Windows.UI.Notifications.ToastTemplateType]::ToastText02
$xml = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent($template)
$lines = $xml.GetElementsByTagName('text')
[void]$lines.Item(0).AppendChild($xml.CreateTextNode($env:GF_TITLE))
[void]$lines.Item(1).AppendChild($xml.CreateTextNode($env:GF_MESSAGE))
$toast = [Windows.UI.Notifications.ToastNotification]::new($xml)
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($env:GF_APP_ID).Show($toast)
"""


def ask_to_notify() -> None:
    """
    Have the system ask the person whether the studio may show notifications, if it needs to. Only
    a Mac does, and it drops the ones sent before they answer.

    Raises:
        OSError: If it couldn't ask.
    """
    if sys.platform == "darwin":
        _run_mac_app({"GF_ACTION": "ask"})


def notify(title: str, message: str) -> None:
    """
    Show a notification. Nothing says whether the person has them turned off.

    Raises:
        OSError: If it couldn't be sent.
    """
    if sys.platform == "darwin":
        _run_mac_app({"GF_ACTION": "notify", "GF_TITLE": title, "GF_MESSAGE": message})
    elif sys.platform == "win32":
        _run(
            [
                powershell(), "-NoProfile", "-NonInteractive", "-Command", WINDOWS_SCRIPT,
            ],
            {
                "GF_APP_ID": APP_ID,
                "GF_APP_TITLE": APP_TITLE,
                "GF_ICON": str(ICONS / "studio.png"),
                "GF_TITLE": title,
                "GF_MESSAGE": message,
            },
        )  # fmt: skip
    else:
        _notify_linux(title, message)


def _notify_linux(title: str, message: str) -> None:
    program = shutil.which("notify-send")
    has_desktop = "DBUS_SESSION_BUS_ADDRESS" in os.environ
    # A training machine often has neither
    if program is None or not has_desktop:
        return
    # The message can have markup in it, so an error's "<" would hide what's after it
    text = html.escape(message, quote=False)
    icon = ICONS / "studio.png"
    _run([program, f"--app-name={APP_TITLE}", f"--icon={icon}", "--", title, text])


def _run_mac_app(variables: dict[str, str]) -> None:
    # Two threads can need the app at once, before it's made, and so can two studios
    with FileLock(Settings.config_folder() / "notifications.lock"):
        app = _mac_app()
    options = [f"--env={name}={value}" for name, value in variables.items()]
    # -n because the app can be open already, asking the person or sending another one
    _run(["/usr/bin/open", "-n", "-g", *options, str(app)])


def _mac_app() -> Path:
    """The app that shows the notifications, made again when anything in it has changed."""
    # A name in quotes in AppleScript, where these two characters need a backslash
    studio_app = str(mac_window_app()).replace("\\", "\\\\").replace('"', '\\"')
    script = MAC_SCRIPT.replace("{studio_app}", studio_app)
    icon = (ICONS / "studio.icns").read_bytes()
    folder = Settings.config_folder() / "notifications"
    # The app keeps its name in the notifications, so it can't say what it's for
    app = folder / f"{APP_TITLE}.app"
    app_icon = app / "Contents" / "Resources" / "applet.icns"
    # Written last, so an app that's half made is made again
    made_from = folder / "made_from.applescript"
    source = f"-- {__version__}\n{script}"
    try:
        is_current = (
            made_from.read_text(encoding="utf-8") == source
            and app_icon.read_bytes() == icon
        )
    except OSError:
        is_current = False
    if is_current:
        return app

    folder.mkdir(parents=True, exist_ok=True)
    made_from.unlink(missing_ok=True)
    script_file = folder / "script.applescript"
    script_file.write_text(script, encoding="utf-8")
    # osacompile fails if there's a half made app in its place
    shutil.rmtree(app, ignore_errors=True)
    _run(["/usr/bin/osacompile", "-o", str(app), str(script_file)])
    script_file.unlink()
    app_icon.write_bytes(icon)
    # Newer versions of macOS use the icon in here instead
    (app_icon.parent / "Assets.car").unlink(missing_ok=True)
    info_file = app / "Contents" / "Info.plist"
    info = plistlib.loads(info_file.read_bytes())
    info.pop("CFBundleIconName", None)
    info |= {
        "CFBundleIdentifier": f"{APP_ID}.notifications",
        "CFBundleShortVersionString": __version__,
        # Keeps it out of the Dock
        "LSUIElement": True,
    }
    info_file.write_bytes(plistlib.dumps(info))
    # "-" signs it without a developer's certificate, which is enough on the Mac that made it
    _run(["/usr/bin/codesign", "--force", "--sign", "-", str(app)])
    _run([MAC_REGISTER, "-f", str(app)])
    made_from.write_text(source, encoding="utf-8")
    return app


def _run(command: list[str], variables: dict[str, str] | None = None) -> None:
    """
    Raises:
        OSError: If the command fails.
    """
    try:
        result = subprocess.run(
            command,
            cwd=NEUTRAL_FOLDER,
            env={**os.environ, **(variables or {})},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=TIMEOUT_SEC,
            **detached_options(),
        )
    except subprocess.TimeoutExpired as error:
        raise OSError(f"{command[0]} took too long") from error
    if result.returncode != 0:
        raise OSError(f"{command[0]} failed: {result.stderr.strip()}")
