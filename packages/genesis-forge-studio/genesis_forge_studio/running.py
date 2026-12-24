"""Finding the studio that's already running, so there's one at a time and its port can change."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from .files import NEUTRAL_FOLDER, FileLock, FileLocked, write_text
from .processes import detached_options, python_env
from .settings import Settings

# How a studio says that it's one, since another app can have its old port
APP_NAME = "genesis-forge-studio"
# How long a studio gets to say what it's doing. It can be slow while it's importing.
REPLY_TIMEOUT_SEC = 10
# How long a studio that's starting gets before it answers. The first start after installing is
# the slowest, since nothing it imports is cached yet.
START_TIMEOUT_SEC = 120
START_CHECK_SEC = 0.25
# How much of the studio's output to show when it doesn't start
OUTPUT_CHARACTERS = 2000


class StudioNotAnswering(Exception):
    """A studio is running, but it can't be reached."""


class StudioNotStarted(Exception):
    """A studio exited while it was starting, or took too long. The message has its output."""


@dataclass(frozen=True)
class RunningStudio:
    """A studio that answered, and what it was doing then."""

    url: str
    #: The path of the open workspace, or None if none is open
    workspace: str | None
    #: Whether a run is training or waiting to
    training: bool
    #: Whether one of its pages has edits that aren't saved
    unsaved_edits: bool

    @classmethod
    def at(cls, url: str) -> RunningStudio | None:
        """The studio at an address, or None if there isn't one."""
        try:
            info = cls.request("GET", f"{url}/api/app").json()
        except (httpx.HTTPError, ValueError):
            return None
        is_studio = isinstance(info, dict) and info.get("app") == APP_NAME
        if not is_studio:
            return None
        return cls(url, info["workspace"], info["training"], info["unsaved_edits"])

    def open_workspace(self, folder: Path) -> None:
        """
        Raises:
            httpx.HTTPStatusError: If the studio refuses. The reply's ``detail`` says why.
        """
        reply = self.request(
            "POST", f"{self.url}/api/workspace", json={"path": str(folder)}
        )
        reply.raise_for_status()

    @staticmethod
    def request(method: str, url: str, **options) -> httpx.Response:
        # A proxy set for the internet can't reach a studio on this computer
        return httpx.request(
            method, url, timeout=REPLY_TIMEOUT_SEC, trust_env=False, **options
        )


class StudioRegistry:
    """
    Where each running studio writes its address, for other ``gf-studio`` commands to find it.

    There's one main studio at a time, which holds a lock while it runs. Others are started with
    ``--separate``, and are only found by the workspace they have open.

    Args:
        separate: Whether this process's studio is a separate one.
        folder: Where the addresses are. Defaults to :meth:`default_folder`.
    """

    def __init__(self, separate: bool = False, folder: Path | None = None):
        self.folder = folder or self.default_folder()
        self.main_address = self.folder / "main.json"
        self._own_address = (
            self.folder / f"{os.getpid()}.json" if separate else self.main_address
        )
        self._lock = FileLock(self.folder / "main.lock")

    @staticmethod
    def default_folder() -> Path:
        folder = Settings.config_folder() / "running"
        if sys.platform.startswith("linux"):
            # Training machines often share one home folder, and each has a studio of its own
            folder /= platform.node()
        return folder

    def main(self) -> RunningStudio | None:
        """The main studio, or None if it isn't running."""
        return self._at_address(self.main_address)

    def with_workspace(self, folder: Path) -> RunningStudio | None:
        """The studio that has a workspace open, or None if none does."""
        workspace = str(folder.resolve())
        for address in self.folder.glob("*.json"):
            studio = self._at_address(address)
            if studio is not None and studio.workspace == workspace:
                return studio
        return None

    @staticmethod
    def _at_address(address: Path) -> RunningStudio | None:
        try:
            url = json.loads(address.read_text(encoding="utf-8"))["url"]
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return RunningStudio.at(url)

    def become_main(self) -> RunningStudio | None:
        """
        Make this process's studio the main one, until it exits.

        Returns:
            None, or the main studio if there already is one.

        Raises:
            StudioNotAnswering: If there is one, but it can't be reached.
        """
        deadline = time.monotonic() + START_TIMEOUT_SEC
        while True:
            try:
                self._lock.acquire()
                return None
            except FileLocked:
                # It may have only just started, or be about to quit
                studio = self.main()
            if studio is not None:
                return studio
            if time.monotonic() >= deadline:
                raise StudioNotAnswering(
                    "The studio is already running, but it isn't answering"
                )
            time.sleep(START_CHECK_SEC)

    def start(self, log_name: str, *options: str) -> RunningStudio:
        """
        Run ``gf-studio`` with no terminal, and wait until the main studio answers.

        Args:
            log_name: The file for its output, in the registry's folder.
            options: Options for ``gf-studio``.

        Raises:
            StudioNotStarted: If it doesn't start.
        """
        python = sys.executable
        if sys.platform == "win32":
            # The shortcut runs pythonw, which has nowhere to print to. The studio does.
            python = str(Path(python).with_name("python.exe"))
        log_path = self.folder / log_name
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w") as log:
            process = subprocess.Popen(
                [python, "-m", f"{__package__}.cli", *options],
                cwd=NEUTRAL_FOLDER,
                env=python_env(),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                # The studio goes on when what started it ends
                **detached_options(),
            )
        deadline = time.monotonic() + START_TIMEOUT_SEC
        while time.monotonic() < deadline:
            studio = self.main()
            if studio is not None:
                return studio
            if process.poll() is not None:
                break
            time.sleep(START_CHECK_SEC)
        output = log_path.read_text(encoding="utf-8", errors="replace")
        raise StudioNotStarted(
            f"The studio didn't start. Its output:\n{output[-OUTPUT_CHARACTERS:]}"
        )

    def add(self, url: str) -> None:
        """Write down this process's studio's address."""
        self.folder.mkdir(parents=True, exist_ok=True)
        write_text(self._own_address, json.dumps({"url": url}))

    def remove(self) -> None:
        """Take this process's studio off the list."""
        self._own_address.unlink(missing_ok=True)
        self._lock.release()
