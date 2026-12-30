"""Fixtures for the studio tests, which never train anything: runs are fake commands."""

import shutil
import sys
from pathlib import Path

import pytest

from genesis_forge_studio import alerts, files
from genesis_forge_studio.code import forget_modules
from genesis_forge_studio.settings import Settings
from genesis_forge_studio.workspace import Workspace

CODE_TRAIN_PY = """
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("-n", "--num_envs", type=int, default=2_048)
parser.add_argument("-i", "--max_iterations", type=int, default=300)
parser.add_argument("-d", "--device", type=str, default="gpu")
parser.add_argument("-e", "--exp_name", type=str, default="walk")
"""


@pytest.fixture(autouse=True)
def own_settings(tmp_path_factory, monkeypatch):
    """Settings of the tests' own, so no test changes the workspace a real studio opens."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path_factory.mktemp("config")))


@pytest.fixture(autouse=True)
def notified(monkeypatch) -> list[tuple[str, ...]]:
    """What the studio would have shown in notifications. Only CI's Windows test shows a real one."""
    shown = []
    monkeypatch.setattr(alerts, "ask_to_notify", lambda: shown.append(("ask",)))
    monkeypatch.setattr(alerts, "notify", lambda *text: shown.append(text))
    return shown


@pytest.fixture(autouse=True)
def trash(tmp_path_factory, monkeypatch) -> Path:
    """A folder that stands in for the computer's trash, so no test puts files in the real one."""
    folder = tmp_path_factory.mktemp("trash")
    monkeypatch.setattr(files, "send2trash", lambda path: shutil.move(path, folder))
    return folder


@pytest.fixture(autouse=True)
def forget_written_modules(tmp_path_factory):
    """
    Forget the modules a test wrote and imported. Otherwise a later test that writes a module of
    the same name is told there's already one.
    """
    yield
    temporary = tmp_path_factory.getbasetemp()
    files = [getattr(m, "__file__", None) for m in list(sys.modules.values())]
    folders = {Path(file).parent for file in files if file}
    for folder in folders:
        if folder.is_relative_to(temporary):
            forget_modules(folder)


@pytest.fixture
def workspace(tmp_path: Path, own_settings) -> Workspace:
    """A workspace with one code experiment and one spec experiment."""
    code = tmp_path / "walker"
    code.mkdir()
    (code / "environment.py").write_text("")
    (code / "train.py").write_text(CODE_TRAIN_PY)

    specs = tmp_path / "specs"
    specs.mkdir()
    (specs / "go2.json").write_text(
        '{"schema_version": 1, "name": "go2", "scene": {"robot": {"file": "go2.urdf"}},'
        ' "training": {"num_envs": 64, "max_iterations": 10}}'
    )
    # The studio runs a workspace's code only when it's trusted
    Settings().trust(tmp_path)
    return Workspace(tmp_path)
