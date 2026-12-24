"""Saving files, and locking them between processes."""

import subprocess
import sys
from pathlib import Path

import pytest

from genesis_forge_studio import files
from genesis_forge_studio.files import FileLock, FileLocked, write_text

# Hold a lock until stdin closes
HOLD_LOCK = """
import pathlib, sys
from genesis_forge_studio.files import FileLock
FileLock(pathlib.Path(sys.argv[1])).acquire()
print("locked", flush=True)
sys.stdin.read()
"""


@pytest.fixture
def lock_holder(tmp_path: Path):
    """Another process that has the lock at ``tmp_path / "lock"``."""
    with subprocess.Popen(
        [sys.executable, "-c", HOLD_LOCK, str(tmp_path / "lock")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as process:
        assert process.stdout.readline() == "locked\n"
        yield process
        process.kill()


def test_a_lock_is_free_once_its_process_is_killed(lock_holder, tmp_path: Path):
    lock = FileLock(tmp_path / "lock")
    with pytest.raises(FileLocked):
        lock.acquire()
    lock_holder.kill()
    with lock, pytest.raises(FileLocked):
        FileLock(lock.path).acquire()
    # Released at the end of the with block
    FileLock(lock.path).acquire()


def test_saving_keeps_line_endings_the_same_on_every_system(tmp_path: Path):
    path = tmp_path / "spec.json"
    write_text(path, "{\n}\n")
    assert path.read_bytes() == b"{\n}\n"


def test_windows_saves_again_when_a_file_is_being_read(tmp_path: Path, monkeypatch):
    path = tmp_path / "spec.json"
    replace = files.os.replace
    refusals = [PermissionError("in use"), PermissionError("in use")]

    def busy_at_first(source, target):
        if refusals:
            raise refusals.pop()
        replace(source, target)

    monkeypatch.setattr(files.sys, "platform", "win32")
    monkeypatch.setattr(files.os, "replace", busy_at_first)
    write_text(path, "saved")
    assert path.read_text() == "saved"

    # A file that stays in use is an error, and nothing is left behind
    monkeypatch.setattr(files, "REPLACE_TIMEOUT_SEC", 0)
    refusals.append(PermissionError("in use"))
    with pytest.raises(PermissionError):
        write_text(path, "not saved")
    assert [file.name for file in tmp_path.iterdir()] == ["spec.json"]
