"""
Robot models to pick from: the ones that come with Genesis and with the studio, the ones in the
workspace, and any file on this computer.

The studio runs on the computer its files are on, so a model is picked by its path rather than
uploaded: a URDF or MJCF finds its meshes by paths relative to itself, which an upload loses.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

from .workspace import SKIP_DIRS, Workspace, walk

# Robots in Genesis's own assets, as a spec refers to them. Its assets hold many more files,
# mostly test scenes and parts, so these are picked by hand: robots that get around on legs,
# which is what Genesis Forge's managers and examples are made for. Arms, hands and drones need
# tasks it has no rewards or actions for yet, though their files can still be browsed to.
# A robot can set `fixed`, which bolts a URDF's base to the world.
BUILT_IN = [
    {"label": "Unitree Go2", "kind": "Quadruped", "file": "urdf/go2/urdf/go2.urdf"},
    {"label": "ANYmal C", "kind": "Quadruped", "file": "urdf/anymal_c/urdf/anymal_c.urdf"},
    {"label": "Ant", "kind": "Quadruped", "file": "xml/ant.xml"},
    {"label": "Humanoid", "kind": "Humanoid", "file": "xml/humanoid.xml"},
    {"label": "Walker", "kind": "Biped, in a plane", "file": "xml/walker.xml"},
]  # fmt: skip

# Robots from the Genesis Forge examples, which Genesis doesn't have. In the repo, models/ links
# to the examples' own folders; a built wheel holds copies of them.
BUNDLED_DIR = Path(__file__).parent / "models"
BUNDLED = [
    {"id": "berkeley_humanoid", "label": "Berkeley Humanoid", "kind": "Humanoid", "file": "berkeley_humanoid.xml"},
    {"id": "freenove_4wd", "label": "Freenove 4WD", "kind": "Four-wheeled car", "file": "Freenove4WD.xml"},
    {"id": "puck", "label": "Puck", "kind": "Two-wheeled balancer", "file": "puck.xml"},
]  # fmt: skip

# Where a robot that comes with the studio is copied to, in the workspace
BUNDLED_COPIES = "robots"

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


def model_files(file: Path) -> list[Path]:
    """
    A URDF or MJCF file, and the files it's made of: its meshes and textures, and the MJCF files
    it includes with theirs. A file that isn't there is left out.
    """
    found: set[Path] = set()
    to_read = [file.resolve()]
    # An included file's paths are relative to the main file's folder
    folders = {file.resolve().parent}
    while to_read:
        path = to_read.pop()
        if path in found:
            continue
        found.add(path)
        if path.suffix.lower() not in ROBOT_SUFFIXES:
            continue
        text = path.read_text(errors="replace")
        # An MJCF can keep its meshes and textures in folders of their own
        for name in re.findall(
            r"\b(?:meshdir|texturedir|assetdir)=[\"']([^\"']+)", text
        ):
            folders.add(file.resolve().parent / name)
        for name in re.findall(r"\bfile(?:name)?=[\"']([^\"']+)", text):
            to_read += _referenced_files(name, folders)
    return sorted(found)


def _referenced_files(name: str, folders: set[Path]) -> list[Path]:
    """
    Where a file named in a robot file is. A URDF's ``package://robot/meshes/hip.stl`` is looked
    for in the folders above the file, since the package's folder is one of them.
    """
    package, _, in_package = name.removeprefix("package://").partition("/")
    is_package = name.startswith("package://")
    candidates = [folder / name for folder in folders]
    if is_package:
        above = {parent for folder in folders for parent in (folder, *folder.parents)}
        candidates = [
            path
            for folder in above
            for path in (folder / package / in_package, folder / in_package)
        ]
    return [path.resolve() for path in candidates if path.is_file()]


def built_in_robots() -> list[dict]:
    """The hand-picked robots, without any this version of Genesis doesn't have."""
    from genesis.utils.misc import get_assets_dir

    assets = Path(get_assets_dir())
    return [
        {**robot, "morph": morph_of(robot["file"])}
        for robot in BUILT_IN
        if (assets / robot["file"]).is_file()
    ]


def bundled_robots() -> list[dict]:
    """The robots that come with the studio. Picking one copies it into the workspace first."""
    return [
        {
            "id": r["id"],
            "label": r["label"],
            "kind": r["kind"],
            "morph": morph_of(r["file"]),
        }
        for r in BUNDLED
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

    def add_bundled(self, robot_id: str) -> dict:
        """
        Copy a robot that comes with the studio into the workspace, unless it's there already, and
        say how the spec refers to it. A copy, rather than the installed files, keeps the spec
        working when the studio is upgraded or the workspace moves to another computer.

        Raises:
            KeyError: when no robot that comes with the studio has this id.
        """
        robot = next((r for r in BUNDLED if r["id"] == robot_id), None)
        if robot is None:
            raise KeyError(f"no robot '{robot_id}' comes with the studio")
        folder = self.workspace.root / BUNDLED_COPIES / robot_id
        if not folder.exists():
            shutil.copytree(BUNDLED_DIR / robot_id, folder)
        file = folder / robot["file"]
        return {"file": self.spec_path(file), "morph": morph_of(file)}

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
