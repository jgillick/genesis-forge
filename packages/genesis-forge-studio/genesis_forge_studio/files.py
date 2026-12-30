"""Writing the studio's files safely, and telling when something else changed one."""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import time
from pathlib import Path

from send2trash import send2trash

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

# Where the studio starts the programs it runs for itself. ``python -m`` imports from the folder
# it's started in first, so in someone else's folder, a file named like a library would run.
NEUTRAL_FOLDER = sys.prefix

# The part of a file's mode that holds its permissions
PERMISSION_BITS = 0o777
# The usual permissions of a new file: you can write to it, and everyone can read it
NEW_FILE_PERMISSIONS = 0o644

# How many characters of the hash to keep, which is enough to tell versions of a file apart
REVISION_LENGTH = 16

# How long to keep trying to replace a file that another program is reading, which Windows
# refuses. Virus scanners and editors do that for a moment after a file changes.
REPLACE_TIMEOUT_SEC = 1.0
RETRY_SEC = 0.05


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
        # The same line endings on every system, so a shared file only changes where it's edited
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as file:
            file.write(text)
        if sys.platform != "win32":
            # mkstemp makes files that only you can read. Use the permissions the file had, or
            # the usual ones for a new file. On Windows, they come from the folder.
            permissions = NEW_FILE_PERMISSIONS
            exists = path.exists()
            if exists:
                permissions = path.stat().st_mode & PERMISSION_BITS
            os.chmod(temporary, permissions)
        _replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


def _replace(source: str, target: Path) -> None:
    deadline = time.monotonic() + REPLACE_TIMEOUT_SEC
    while True:
        try:
            os.replace(source, target)
            return
        except PermissionError:
            may_be_in_use = sys.platform == "win32"
            is_late = time.monotonic() >= deadline
            if not may_be_in_use or is_late:
                raise
        time.sleep(RETRY_SEC)


def revision(text: str) -> str:
    """A short name for this version of a file's text, which changes whenever the text does."""
    return hashlib.sha256(text.encode()).hexdigest()[:REVISION_LENGTH]


class FileLocked(Exception):
    """Another process has the lock."""


class FileLock:
    """
    A lock that one process can have at a time. The system lets go of it when the process exits,
    even if it crashes.

    Args:
        path: The file to lock, which is made if it isn't there.
    """

    def __init__(self, path: Path):
        self.path = path
        self._descriptor: int | None = None

    def acquire(self, wait: bool = False) -> None:
        """
        Args:
            wait: Wait for the process that has the lock, instead of raising.

        Raises:
            FileLocked: If another process has the lock.
        """
        if self._descriptor is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self.path, os.O_RDWR | os.O_CREAT, NEW_FILE_PERMISSIONS)
        is_locked = self._try_lock(descriptor)
        while not is_locked:
            if not wait:
                os.close(descriptor)
                raise FileLocked(f"{self.path} is locked")
            time.sleep(RETRY_SEC)
            is_locked = self._try_lock(descriptor)
        self._descriptor = descriptor

    @staticmethod
    def _try_lock(descriptor: int) -> bool:
        try:
            if sys.platform == "win32":
                # Windows locks a range of bytes, which doesn't have to be in the file yet
                msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError):
            return False
        return True

    def release(self) -> None:
        if self._descriptor is not None:
            if sys.platform == "win32":
                # Closing the file unlocks it too, but Windows doesn't say how soon
                msvcrt.locking(self._descriptor, msvcrt.LK_UNLCK, 1)
            os.close(self._descriptor)
            self._descriptor = None

    def __enter__(self) -> FileLock:
        self.acquire(wait=True)
        return self

    def __exit__(self, *error: object) -> None:
        self.release()


class WorkspaceLock:
    """
    Keeps two copies of the studio from opening the same workspace.

    Each copy would write its own list of runs over the other's, and train on the same GPU at
    the same time.

    Args:
        state_dir: The workspace's ``.studio`` folder.
    """

    def __init__(self, state_dir: Path):
        self.folder = state_dir.parent
        self._lock = FileLock(state_dir / "lock")

    def acquire(self) -> None:
        """
        Raises:
            WorkspaceInUseError: If another copy of the studio has the workspace open.
        """
        try:
            self._lock.acquire()
        except FileLocked:
            raise WorkspaceInUseError(
                f"{self.folder} is already open in another copy of the studio"
            ) from None

    def release(self) -> None:
        self._lock.release()


def move_to_trash(path: Path) -> None:
    """
    Move a file or folder to the computer's trash, if it's there.

    Raises:
        OSError: If it can't be moved.
    """
    is_there = os.path.lexists(path)
    if is_there:
        send2trash(path)
