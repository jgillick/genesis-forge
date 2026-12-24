"""Writing the studio's files safely, and telling when something else changed one."""

from __future__ import annotations

import fcntl
import hashlib
import os
import sys
import tempfile
from pathlib import Path

# Where the studio starts the programs it runs for itself. ``python -m`` imports from the folder
# it's started in first, so in someone else's folder, a file named like a library would run.
NEUTRAL_FOLDER = sys.prefix

# The part of a file's mode that holds its permissions
PERMISSION_BITS = 0o777
# The usual permissions of a new file: you can write to it, and everyone can read it
NEW_FILE_PERMISSIONS = 0o644

# How many characters of the hash to keep, which is enough to tell versions of a file apart
REVISION_LENGTH = 16


class FileChangedError(Exception):
    """A file isn't the version an edit started from, so saving would undo someone's change."""


class WorkspaceInUseError(Exception):
    """Another copy of the studio has the workspace open."""


def write_text(path: Path, text: str) -> None:
    """
    Replace a file's contents all at once.

    The text goes to a temporary file first, which then replaces the old file. If the disk fills
    up or the studio is stopped part way through, the old file is still whole.
    """
    # Write through a link, rather than replacing the link with a file
    path = path.resolve()
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(text)
        # mkstemp makes files that only you can read. Use the permissions the file had, or
        # the usual ones for a new file.
        permissions = NEW_FILE_PERMISSIONS
        exists = path.exists()
        if exists:
            permissions = path.stat().st_mode & PERMISSION_BITS
        os.chmod(temporary, permissions)
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


def revision(text: str) -> str:
    """A short name for this version of a file's text, which changes whenever the text does."""
    return hashlib.sha256(text.encode()).hexdigest()[:REVISION_LENGTH]


class WorkspaceLock:
    """
    Keeps two copies of the studio from opening the same workspace.

    Each copy would write its own list of runs over the other's, and train on the same GPU at
    the same time. The system lets go of the lock when the studio exits, even if it crashes.

    Args:
        state_dir: The workspace's ``.studio`` folder.
    """

    def __init__(self, state_dir: Path):
        self.path = state_dir / "lock"
        self._descriptor: int | None = None

    def acquire(self) -> None:
        """
        Raises:
            WorkspaceInUseError: If another copy of the studio has the workspace open.
        """
        if self._descriptor is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self.path, os.O_RDWR | os.O_CREAT, NEW_FILE_PERMISSIONS)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(descriptor)
            folder = self.path.parent.parent
            raise WorkspaceInUseError(
                f"{folder} is already open in another copy of the studio"
            ) from None
        self._descriptor = descriptor

    def release(self) -> None:
        if self._descriptor is not None:
            os.close(self._descriptor)
            self._descriptor = None
