"""Tests for how the preview worker places a robot, with a fake in place of Genesis's entity."""

from types import SimpleNamespace

import genesis as gs
import numpy as np
import pytest
import torch

from genesis_forge_studio.preview import robot as preview_robot

BASE_HEIGHT_IN_FILE = 0.793
FOOT_BELOW_BASE = 0.758


class FakeEntity:
    """A robot with only a base, whose lowest point is a set distance below it."""

    n_geoms = 1
    joints = ()

    def __init__(self):
        self.links = [SimpleNamespace(name="pelvis", idx_local=0)]
        self.base_link = SimpleNamespace(
            get_pos=lambda: self.pos, get_quat=lambda: self.quat
        )

    def set_pos(self, pos):
        self.pos = torch.tensor(np.asarray(pos))

    def set_quat(self, quat):
        self.quat = torch.tensor(np.asarray(quat))

    def get_links_pos(self):
        return self.pos[None]

    def get_links_quat(self):
        return self.quat[None]

    def get_AABB(self):
        low = self.pos - torch.tensor([0.0, 0.0, FOOT_BELOW_BASE])
        return torch.stack([low, self.pos])


@pytest.fixture
def pose(monkeypatch):
    """Pose a robot whose file has its base at standing height, as an MJCF often does."""
    # Set by gs.init(), and read by Genesis's quaternion functions
    monkeypatch.setattr(gs, "EPS", float(np.finfo(np.float32).eps), raising=False)
    file_pose = (np.array([0.0, 0.0, BASE_HEIGHT_IN_FILE]), np.array([1.0, 0, 0, 0]))
    monkeypatch.setitem(preview_robot._built, "g1", FakeEntity())
    monkeypatch.setitem(preview_robot._file_poses, "g1", file_pose)

    def pose(pos, quat=(1.0, 0.0, 0.0, 0.0)) -> dict:
        return preview_robot.pose_robot("g1", {}, ".", {}, list(pos), list(quat))

    return pose


def test_the_pose_in_the_robots_file_is_read_before_the_robot_moves(monkeypatch):
    entity = FakeEntity()
    entity.set_pos([0.0, 0.0, BASE_HEIGHT_IN_FILE])
    entity.set_quat([1.0, 0.0, 0.0, 0.0])
    scene = SimpleNamespace(add_entity=lambda morph: entity, build=lambda: None)
    monkeypatch.setattr(gs, "EPS", float(np.finfo(np.float32).eps), raising=False)
    monkeypatch.setattr(gs, "Scene", lambda **options: scene)
    monkeypatch.setattr(gs.morphs, "MJCF", lambda **options: None)
    monkeypatch.setattr(preview_robot, "report_stage", lambda stage: None)
    monkeypatch.setattr(preview_robot, "_built", {})
    monkeypatch.setattr(preview_robot, "_file_poses", {})
    robot = {"file": "g1.xml", "morph": "MJCF"}
    for z in (0.1, -0.035):
        posed = preview_robot.pose_robot(
            "g1", robot, ".", {}, [0.0, 0.0, z], [1.0, 0.0, 0.0, 0.0]
        )
        [link] = posed["links"]
        assert link["pos"][2] == pytest.approx(BASE_HEIGHT_IN_FILE + z)


def test_the_height_in_the_robots_file_is_added_to_the_specs(pose):
    posed = pose([0.5, 0.0, -0.035])
    assert posed["links"][0]["pos"] == pytest.approx([0.5, 0.0, 0.758])
    assert posed["lowest"] == pytest.approx(0.0, abs=1e-6)


def test_posing_again_doesnt_add_the_files_height_twice(pose):
    first = pose([0.0, 0.0, 0.1])
    assert pose([0.0, 0.0, 0.1]) == first


def test_the_specs_rotation_turns_the_pose_in_the_robots_file(pose):
    # A quarter turn about y swings the file's height around to x
    quarter_turn = [np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0]
    [link] = pose([0.0, 0.0, 0.2], quarter_turn)["links"]
    assert link["pos"] == pytest.approx([BASE_HEIGHT_IN_FILE, 0.0, 0.2], abs=1e-6)
    assert link["quat"] == pytest.approx(quarter_turn)
