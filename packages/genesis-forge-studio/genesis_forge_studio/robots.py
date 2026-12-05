"""
Robot models to pick from: the ones that come with Genesis, the ones in the workspace, and any
file on this computer.

The studio runs on the computer its files are on, so a model is picked by its path rather than
uploaded: a URDF or MJCF finds its meshes by paths relative to itself, which an upload loses.
"""

from __future__ import annotations

import os
from pathlib import Path

from .workspace import SKIP_DIRS, Workspace, walk

# Robots in Genesis's own assets, as a spec refers to them. Its assets hold many more files,
# mostly test scenes and parts, so these are picked by hand. `fixed` bolts a URDF's base to the
# world; an MJCF says that itself, by whether its base has a free joint, and Genesis refuses the
# option for one.
BUILT_IN = [
    {"label": "Unitree Go2", "kind": "Quadruped", "file": "urdf/go2/urdf/go2.urdf"},
    {"label": "ANYmal C", "kind": "Quadruped", "file": "urdf/anymal_c/urdf/anymal_c.urdf"},
    {"label": "Ant", "kind": "Quadruped", "file": "xml/ant.xml"},
    {"label": "Humanoid", "kind": "Humanoid", "file": "xml/humanoid.xml"},
    {"label": "Walker", "kind": "Biped, in a plane", "file": "xml/walker.xml"},
    {"label": "Franka Panda", "kind": "Arm", "file": "xml/franka_emika_panda/panda.xml"},
    {"label": "KUKA iiwa", "kind": "Arm", "file": "urdf/kuka_iiwa/model.urdf", "fixed": True},
    {"label": "UR5e", "kind": "Arm", "file": "xml/universal_robots_ur5e/ur5e.xml"},
    {"label": "Shadow Hand", "kind": "Hand", "file": "urdf/shadow_hand/shadow_hand.urdf", "fixed": True},
    {"label": "Crazyflie 2.X", "kind": "Drone", "file": "urdf/drones/cf2x.urdf"},
    {"label": "Two-link arm", "kind": "Arm, for trying things", "file": "urdf/simple/two_link_arm.urdf", "fixed": True},
]  # fmt: skip

ROBOT_SUFFIXES = (".urdf", ".xml", ".mjcf")


def morph_of(path: Path | str) -> str:
    return "URDF" if str(path).lower().endswith(".urdf") else "MJCF"


def is_robot_file(path: Path) -> bool:
    """A URDF, or an XML file that's MJCF rather than, say, a launch file."""
    suffix = path.suffix.lower()
    if suffix == ".urdf":
        return True
    if suffix not in ROBOT_SUFFIXES:
        return False
    try:
        with path.open(errors="replace") as f:
            return "<mujoco" in f.read(4096)
    except OSError:
        return False


def built_in_robots() -> list[dict]:
    """The hand-picked robots, without any this version of Genesis doesn't have."""
    from genesis.utils.misc import get_assets_dir

    assets = Path(get_assets_dir())
    return [
        {**robot, "morph": morph_of(robot["file"])}
        for robot in BUILT_IN
        if (assets / robot["file"]).is_file()
    ]


class RobotFiles:
    """
    Robot model files, and their paths as a spec in ``spec_dir`` would write them.

    Args:
        workspace: The studio's workspace, which robots are looked for in.
        spec_dir: The folder of the spec the robot is for. Paths are written relative to it.
    """

    def __init__(self, workspace: Workspace, spec_dir: Path):
        self.workspace = workspace
        self.spec_dir = spec_dir.resolve()

    def spec_path(self, file: Path) -> str:
        """
        How a spec refers to ``file``: relative to the spec's folder when the two share the
        workspace or the checkout, so the spec still works moved with them; otherwise absolute.
        """
        file = file.resolve()
        for base in (self.workspace.root, self.workspace.repo_root):
            if (
                base is not None
                and file.is_relative_to(base)
                and self.spec_dir.is_relative_to(base)
            ):
                return os.path.relpath(file, self.spec_dir)
        return str(file)

    def in_workspace(self) -> list[dict]:
        """The robot files under the workspace's folders, like an example's own URDF."""
        found: dict[Path, dict] = {}
        for root in self.workspace.search_roots:
            for path in walk(root, max_depth=6, suffixes=ROBOT_SUFFIXES):
                if path.is_file() and path not in found and is_robot_file(path):
                    found[path] = {
                        "label": path.name,
                        "where": self.workspace.label(path.parent),
                        "file": self.spec_path(path),
                        "morph": morph_of(path),
                    }
        return sorted(found.values(), key=lambda r: (r["where"], r["label"]))

    def folder(self, path: Path | None) -> dict:
        """A folder's subfolders and robot files, for browsing to one. The spec's folder by default."""
        folder = (path or self.spec_dir).expanduser().resolve()
        if not folder.is_dir():
            raise NotADirectoryError(f"{folder} isn't a folder")
        folders, robots = [], []
        for child in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
            if child.name.startswith(".") or child.name in SKIP_DIRS:
                continue
            if child.is_dir():
                folders.append(child.name)
            elif is_robot_file(child):
                robots.append(
                    {
                        "name": child.name,
                        "file": self.spec_path(child),
                        "morph": morph_of(child),
                    }
                )
        return {
            "path": str(folder),
            "parent": str(folder.parent) if folder.parent != folder else None,
            "home": str(Path.home()),
            "folders": folders,
            "robots": robots,
        }
