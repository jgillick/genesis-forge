"""Fixtures for the studio tests, which never train anything: runs are fake commands."""

from pathlib import Path

import pytest

from genesis_forge_studio.workspace import Workspace

CODE_TRAIN_PY = """
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("-n", "--num_envs", type=int, default=2_048)
parser.add_argument("-i", "--max_iterations", type=int, default=300)
parser.add_argument("-d", "--device", type=str, default="gpu")
parser.add_argument("-e", "--exp_name", type=str, default="walk")
"""


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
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
    return Workspace(tmp_path)
