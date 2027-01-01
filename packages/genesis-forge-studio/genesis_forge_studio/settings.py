"""
The studio's own settings, kept for every workspace: the workspace it opens to, the ones opened
before it, the ones it may run code from, and whether it shows alerts.

They're in ``$XDG_CONFIG_HOME/genesis-forge-studio/settings.json``, or under ``~/.config`` when
that isn't set, so a studio started from any folder opens where the last one was.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .files import FileLock, write_text

logger = logging.getLogger(__name__)

# How many workspaces the studio offers to go back to
MAX_RECENT = 10


class Settings:
    """
    The settings file, read when made and written with each change.

    Args:
        path: Where it is. Defaults to :meth:`default_path`.
    """

    def __init__(self, path: Path | None = None):
        self.path = path or self.default_path()
        self._load()

    def _load(self) -> None:
        data = self._read()
        #: The workspaces opened before, the latest first
        self.recent = self._paths(data, "recent_workspaces")
        #: The workspaces whose code the person has said the studio may run
        self.trusted = self._paths(data, "trusted_workspaces")
        self._alerts = data.get("alerts") is not False

    @staticmethod
    def default_path() -> Path:
        """The settings file in the user's config folder."""
        return Settings.config_folder() / "settings.json"

    @staticmethod
    def config_folder() -> Path:
        """Where the studio keeps what it remembers between workspaces."""
        parent = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
        return Path(parent) / "genesis-forge-studio"

    def _read(self) -> dict:
        """What's in the settings file, or an empty dict if there's nothing usable in it."""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except OSError:
            # No settings yet
            return {}
        except ValueError as error:
            # Keep a copy of the file, since the next change writes over it
            backup = self.path.with_suffix(".broken.json")
            shutil.copyfile(self.path, backup)
            logger.warning(
                "Starting over with new settings, because %s couldn't be read (%s). "
                "It's kept as %s.",
                self.path,
                error,
                backup,
            )
            return {}
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _paths(data: dict, key: str) -> list[str]:
        """The paths listed under ``key``, leaving out anything that isn't text."""
        paths = data.get(key)
        if not isinstance(paths, list):
            return []
        return [path for path in paths if isinstance(path, str)]

    @property
    def workspace(self) -> Path | None:
        """The workspace opened last, if it's still there."""
        recent = self.recent_workspaces()
        return Path(recent[0]) if recent else None

    def recent_workspaces(self) -> list[str]:
        """The workspaces opened before, the latest first, without any since deleted."""
        return [path for path in self.recent if Path(path).is_dir()]

    def opened(self, workspace: Path) -> None:
        """Remember a workspace as the one to open next time."""
        opened = str(workspace.resolve())
        with self._latest():
            others = [path for path in self.recent if path != opened]
            self.recent = [opened, *others][:MAX_RECENT]

    def trusts(self, workspace: Path) -> bool:
        return str(workspace.resolve()) in self.trusted

    def trust(self, workspace: Path) -> None:
        """Remember that the studio may run the code in a workspace."""
        already_trusted = self.trusts(workspace)
        if already_trusted:
            return
        with self._latest():
            # Another studio may have added it since this one read the file
            already_trusted = self.trusts(workspace)
            if not already_trusted:
                self.trusted.append(str(workspace.resolve()))

    @property
    def alerts(self) -> bool:
        """
        Whether to alert the person when a run finishes or fails. It's read from the file each
        time, since they may have changed it in another studio.
        """
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # Keep the last choice
            return self._alerts
        self._alerts = not isinstance(data, dict) or data.get("alerts") is not False
        return self._alerts

    def set_alerts(self, on: bool) -> None:
        """Turn the alerts about runs on or off."""
        with self._latest():
            self._alerts = on

    @contextmanager
    def _latest(self) -> Iterator[None]:
        """
        Change the settings as they are in the file now, then save them. Another studio can have
        changed the file since this one read it, and those changes would be lost otherwise.
        """
        with FileLock(self.path.with_suffix(".lock")):
            self._load()
            yield
            self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "recent_workspaces": self.recent,
            "trusted_workspaces": self.trusted,
            "alerts": self._alerts,
        }
        write_text(self.path, json.dumps(data, indent=2) + "\n")
