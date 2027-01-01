"""
The studio's window, which shows its page with the system's own web view.

It runs in a process of its own, since a window needs a process's main thread, and so does the
studio's server.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import uuid
from pathlib import Path

import webview
from webview.errors import JavascriptException, WebViewException

from . import __version__
from .running import RunningStudio, StudioRegistry
from .settings import Settings
from .shortcut import APP_ID, APP_TITLE, ICONS

# How often to check whether the studio has shown an alert
ALERT_CHECK_SEC = 2
# Windows's FLASHW_ALL and FLASHW_TIMERNOFG: flash the taskbar until the window is in front
FLASH_UNTIL_SEEN = 0x3 | 0xC
SIZE = (1440, 900)
MIN_SIZE = (800, 500)
# The page's background, to show until the page does. The same as --bg in the frontend's base.css.
LIGHT_BACKGROUND = "#f2f5f7"
DARK_BACKGROUND = "#0c1015"
# For the About panel and alerts
MAC_ICON_SIZE = (64, 64)


class NativeWindow:
    """
    A window that shows the studio.

    Args:
        url: The studio's address.
    """

    def __init__(self, url: str):
        self._url = url
        self._may_close = False
        self._question: threading.Thread | None = None
        self._window = webview.create_window(
            APP_TITLE,
            self._new_page_url(),
            width=SIZE[0],
            height=SIZE[1],
            min_size=MIN_SIZE,
            text_select=True,
            background_color=self._background_color(),
        )
        # The page calls this as window.pywebview.api.close()
        self._window.expose(self.close)
        self._window.events.closing += self._on_closing

    @staticmethod
    def _background_color() -> str:
        """The page's background in the system's theme, light or dark."""
        is_dark = False
        if sys.platform == "darwin":
            import AppKit

            # It's only set in dark mode
            defaults = AppKit.NSUserDefaults.standardUserDefaults()
            is_dark = defaults.stringForKey_("AppleInterfaceStyle") == "Dark"
        elif sys.platform == "win32":
            import winreg

            key = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"
            try:
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as theme:
                    uses_light, _ = winreg.QueryValueEx(theme, "AppsUseLightTheme")
            except OSError:
                # Windows only saves it once someone has picked a theme
                uses_light = True
            is_dark = not uses_light
        return DARK_BACKGROUND if is_dark else LIGHT_BACKGROUND

    def show(self) -> None:
        """Show the window until it closes."""
        webview.settings["ALLOW_DOWNLOADS"] = True
        if sys.platform == "win32":
            self._prepare_windows()
        elif sys.platform == "darwin":
            self._window.events.before_show += self._prepare_mac
        # A daemon, unlike the thread webview.start would make. The process has to end if the
        # window can't open, for the studio to use a browser instead.
        threading.Thread(target=self._watch_alerts, daemon=True).start()
        webview.start(
            # Otherwise, the page forgets what it saved, like the panels that were collapsed
            private_mode=False,
            storage_path=str(Settings.config_folder() / "window"),
            # A Mac takes its icon from the app
            icon=str(ICONS / "studio.ico") if sys.platform == "win32" else None,
        )

    def close(self) -> None:
        """Close the window without asking the page."""
        self._may_close = True
        self._window.destroy()

    def _new_page_url(self) -> str:
        """The page's address, with a part that's never been used, so no saved copy can be shown."""
        return f"{self._url}/?opened={uuid.uuid4().hex}"

    def _reload(self) -> None:
        """Load the page again. The page asks first if that would lose edits."""
        # A page that's there reloads itself
        if not self._ask_page("studioAskToReload"):
            self._window.load_url(self._new_page_url())

    def _on_closing(self) -> bool:
        """
        Have the page ask before it loses edits or stops a run, since a web view doesn't.

        Returns:
            Whether to close the window now.
        """
        # A page that hasn't answered since the last try is stuck
        is_stuck = self._question is not None and self._question.is_alive()
        if self._may_close or is_stuck:
            return True
        # The page can't answer until this returns
        self._question = threading.Thread(target=self._close_page, daemon=True)
        self._question.start()
        return False

    def _close_page(self) -> None:
        # A page that's there closes the window itself, once it's ready to
        if not self._ask_page("studioAskToClose"):
            self.close()

    def _ask_page(self, function: str) -> bool:
        """Call one of the page's functions. Returns whether the page was there to ask."""
        script = f"Boolean(window.{function} && (window.{function}(), true))"
        try:
            return bool(self._window.evaluate_js(script))
        except (JavascriptException, WebViewException):
            # The page never loaded, or it's broken
            return False

    def _watch_alerts(self) -> None:
        """
        Ask for attention each time the studio alerts the person about a run. That shows even when
        notifications are off. This runs in a thread until the process ends.
        """
        seen = None
        while True:
            studio = RunningStudio.at(self._url)
            if studio is not None:
                has_new = seen is not None and studio.alert_count > seen
                seen = studio.alert_count
                if has_new:
                    self._ask_for_attention()
            time.sleep(ALERT_CHECK_SEC)

    def _ask_for_attention(self) -> None:
        """Bounce the icon in the Dock, or flash the taskbar. Does nothing for the window in front."""
        if sys.platform == "darwin":
            import AppKit
            from PyObjCTools import AppHelper

            AppHelper.callAfter(
                lambda: AppKit.NSApp.requestUserAttention_(
                    AppKit.NSInformationalRequest
                )
            )
        elif sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class FlashInfo(ctypes.Structure):
                _fields_ = (
                    ("cbSize", wintypes.UINT),
                    ("hwnd", wintypes.HWND),
                    ("dwFlags", wintypes.DWORD),
                    ("uCount", wintypes.UINT),
                    ("dwTimeout", wintypes.DWORD),
                )

            info = FlashInfo(
                ctypes.sizeof(FlashInfo),
                self._window.native.Handle.ToInt64(),
                FLASH_UNTIL_SEEN,
                0,
                0,
            )
            ctypes.windll.user32.FlashWindowEx(ctypes.byref(info))

    @staticmethod
    def _prepare_windows() -> None:
        import ctypes

        from webview.platforms import winforms

        # Without Edge's web view, this would be Internet Explorer, which can't show the page
        if winforms.renderer != "edgechromium":
            sys.exit("The studio's window needs the Microsoft Edge WebView2 Runtime")
        # Or the taskbar groups the window with Python's
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)

    def _prepare_mac(self) -> None:
        import AppKit
        import objc
        from PyObjCTools import AppHelper

        # The program that's running is Python, so the menus and About panel would show its name
        info = AppKit.NSBundle.mainBundle().infoDictionary()
        info["CFBundleName"] = APP_TITLE
        info["CFBundleShortVersionString"] = __version__
        app_icon = AppKit.NSRunningApplication.currentApplication().icon()
        app_icon.setSize_(MAC_ICON_SIZE)

        # Or macOS adds menu items for these
        AppKit.NSWindow.setAllowsAutomaticWindowTabbing_(False)
        AppKit.NSUserDefaults.standardUserDefaults().registerDefaults_(
            {
                "NSDisabledDictationMenuItem": True,
                "NSDisabledCharacterPaletteMenuItem": True,
            }
        )

        # Remembers the window's size and place
        self._window.native.setFrameAutosaveName_("studio")

        # Without an icon, these show the one of the folder that Python is in

        class Alert(AppKit.NSAlert):
            def runModal(self) -> int:
                self.setIcon_(app_icon)
                return objc.super(Alert, self).runModal()

        # pywebview makes the page's alerts, and has no setting for their icon
        AppKit.NSAlert = Alert

        class AboutPanel(AppKit.NSObject):
            def show_(self, sender) -> None:
                AppKit.NSApp.orderFrontStandardAboutPanelWithOptions_(
                    {AppKit.NSAboutPanelOptionApplicationIcon: app_icon}
                )

        reload = self._reload

        class Reloader(AppKit.NSObject):
            def reload_(self, sender) -> None:
                # The page can't answer until this returns
                threading.Thread(target=reload, daemon=True).start()

        # Menu items don't keep their target
        self._about_panel = AboutPanel.alloc().init()
        self._reloader = Reloader.alloc().init()

        def finish_menus() -> None:
            about = AppKit.NSApp.mainMenu().itemAtIndex_(0).submenu().itemAtIndex_(0)
            about.setTarget_(self._about_panel)
            about.setAction_("show:")
            # The app, Edit and View menus are pywebview's
            edit_item, view_item = AppKit.NSApp.mainMenu().itemArray()[1:3]
            edit = edit_item.submenu()
            # macOS adds its own items to a menu for editing text, like AutoFill
            for item in edit.itemArray():
                if item.action() not in ("cut:", "copy:", "paste:", "selectAll:"):
                    edit.removeItem_(item)
            # Too little is left for a View menu
            full_screen = view_item.submenu().itemAtIndex_(0)
            view_item.submenu().removeItem_(full_screen)
            AppKit.NSApp.mainMenu().removeItem_(view_item)

            menu = AppKit.NSMenu.alloc().initWithTitle_("Window")
            menu.addItemWithTitle_action_keyEquivalent_(
                "Reload", "reload:", "r"
            ).setTarget_(self._reloader)
            menu.addItem_(AppKit.NSMenuItem.separatorItem())
            menu.addItemWithTitle_action_keyEquivalent_(
                "Minimize", "performMiniaturize:", "m"
            )
            menu.addItem_(full_screen)
            menu.addItemWithTitle_action_keyEquivalent_("Close", "performClose:", "w")
            item = AppKit.NSMenuItem.alloc().init()
            item.setSubmenu_(menu)
            AppKit.NSApp.mainMenu().addItem_(item)

        # The app has no menus until it runs
        AppHelper.callAfter(finish_menus)


def show_window(url: str) -> None:
    """Show the studio at an address until its window closes, then exit."""
    studio = RunningStudio.at(url) if sys.platform == "darwin" else None
    if studio is None:
        NativeWindow(url).show()
    else:
        _show_only_window(url, studio)
    # The page's last call into Python leaves a thread waiting for the page, which is gone. That
    # would keep the process from ending.
    os._exit(0)


def _show_only_window(url: str, studio: RunningStudio) -> None:
    """
    Show a studio's window, or bring it to the front if it's already open. On a Mac, each window
    has its own icon in the Dock, so a second one would look like a second studio.
    """
    process_file = StudioRegistry.default_folder() / f"{studio.process_id}.window"
    if _bring_to_front(process_file):
        return
    process_file.parent.mkdir(parents=True, exist_ok=True)
    process_file.write_text(str(os.getpid()))
    try:
        NativeWindow(url).show()
    finally:
        process_file.unlink(missing_ok=True)


def _bring_to_front(process_file: Path) -> bool:
    """Bring the window of the process in a file to the front. Returns False if it has closed."""
    import AppKit

    try:
        process_id = int(process_file.read_text())
    except (OSError, ValueError):
        return False
    app = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(
        process_id
    )
    # After a crash, the file stays, and another program can have the process id
    is_window = app is not None and app.bundleIdentifier() == APP_ID
    if not is_window:
        return False
    # macOS only lets the app in front hand that over
    this_app = AppKit.NSApplication.sharedApplication()
    if this_app.respondsToSelector_("yieldActivationToApplication:"):
        this_app.yieldActivationToApplication_(app)
    app.activateWithOptions_(AppKit.NSApplicationActivateAllWindows)
    return True


if __name__ == "__main__":
    show_window(sys.argv[1])
