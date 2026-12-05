"""Finding robot model files to pick from."""

from pathlib import Path

import pytest

from genesis_forge_studio.robots import RobotFiles, is_robot_file
from genesis_forge_studio.workspace import Workspace

URDF = '<robot name="r"><link name="base"/></robot>'
MJCF = '<mujoco model="m"><worldbody/></mujoco>'


@pytest.fixture
def robots(workspace: Workspace) -> RobotFiles:
    models = workspace.root / "walker" / "models"
    models.mkdir()
    (models / "walker.urdf").write_text(URDF)
    (models / "walker.xml").write_text(MJCF)
    # XML that isn't a robot, like a launch file
    (models / "launch.xml").write_text("<launch></launch>")
    return RobotFiles(workspace, workspace.root / "specs")


def test_only_urdf_and_mjcf_are_robots(robots: RobotFiles):
    models = robots.workspace.root / "walker" / "models"
    assert is_robot_file(models / "walker.urdf")
    assert is_robot_file(models / "walker.xml")
    assert not is_robot_file(models / "launch.xml")


def test_finds_robots_in_the_workspace(robots: RobotFiles):
    assert robots.in_workspace() == [
        {"label": "walker.urdf", "where": "walker/models", "file": "../walker/models/walker.urdf", "morph": "URDF"},
        {"label": "walker.xml", "where": "walker/models", "file": "../walker/models/walker.xml", "morph": "MJCF"},
    ]  # fmt: skip


def test_a_file_outside_the_workspace_is_absolute(robots: RobotFiles, tmp_path: Path):
    elsewhere = tmp_path.parent / f"{tmp_path.name}-elsewhere.urdf"
    elsewhere.write_text(URDF)
    try:
        assert robots.spec_path(elsewhere) == str(elsewhere.resolve())
    finally:
        elsewhere.unlink()


def test_folder_lists_subfolders_and_robots(robots: RobotFiles):
    (robots.workspace.root / "walker" / ".hidden").mkdir()
    walker = robots.folder(robots.workspace.root / "walker")
    assert "models" in walker["folders"]
    assert ".hidden" not in walker["folders"]
    assert walker["parent"] == str(robots.workspace.root)

    models = robots.folder(robots.workspace.root / "walker" / "models")
    assert models["folders"] == []
    assert [r["name"] for r in models["robots"]] == ["walker.urdf", "walker.xml"]

    # The spec's folder by default
    assert robots.folder(None)["path"] == str(robots.spec_dir)


def test_folder_that_isnt_one(robots: RobotFiles):
    with pytest.raises(NotADirectoryError):
        robots.folder(robots.workspace.root / "nope")
