"""
The studio's own settings, kept for every workspace: the workspace it opens to, and the ones
opened before it.

They're in ``$XDG_CONFIG_HOME/genesis-forge-studio/settings.json``, or under ``~/.config`` when
that isn't set, so a studio started from any folder opens where the last one was.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path

from .files import write_text

logger = logging.getLogger(__name__)

# How many workspaces the studio offers to go back to
MAX_RECENT = 10


def settings_path() -> Path:
    config = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(config) / "genesis-forge-studio" / "settings.json"


class Settings:
    """
    The settings file, read when made and written with each change.

    Args:
        path: Where it is. Defaults to :func:`settings_path`.
    """

    def __init__(self, path: Path | None = None):
        self.path = path or settings_path()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except OSError:
            # No settings yet
            data = {}
        except ValueError as e:
            # Keep it, since the next change writes the settings over it
            backup = self.path.with_suffix(".broken.json")
            shutil.copyfile(self.path, backup)
            logger.warning(
                "Starting over with new settings, because %s couldn't be read (%s). "
                "It's kept as %s.",
                self.path,
                e,
                backup,
            )
            data = {}
        if not isinstance(data, dict):
            data = {}
        recent = data.get("recent_workspaces")
        self.recent: list[str] = (
            [p for p in recent if isinstance(p, str)]
            if isinstance(recent, list)
            else []
        )

    @property
    def workspace(self) -> Path | None:
        """The workspace opened last, if it's still there."""
        for path in self.recent:
            if Path(path).is_dir():
                return Path(path)
        return None

    def recent_workspaces(self) -> list[str]:
        """The workspaces opened before, the latest first, without any since deleted."""
        return [path for path in self.recent if Path(path).is_dir()]

    def opened(self, workspace: Path) -> None:
        """Remember a workspace as the one to open next time."""
        path = str(workspace.resolve())
        self.recent = [path, *(p for p in self.recent if p != path)][:MAX_RECENT]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"recent_workspaces": self.recent}, indent=2) + "\n"
        write_text(self.path, text)
