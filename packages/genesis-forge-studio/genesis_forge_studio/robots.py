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

from .workspace import Workspace, folder_info, visible_children, walk

# Robots in Genesis's own assets, with their files as a spec refers to them. The assets hold many
# more files, mostly test scenes and parts, so these are picked by hand. They all walk on legs,
# which Genesis Forge's managers and examples are made for. Genesis Forge has no rewards or
# actions for arms, hands and drones yet, but you can still browse to their files.
# An entry can also have "fixed": True, which bolts a URDF's base to the world.
BUILT_IN = [
    {"label": "Unitree Go2", "kind": "Quadruped", "file": "urdf/go2/urdf/go2.urdf"},
    {"label": "ANYmal C", "kind": "Quadruped", "file": "urdf/anymal_c/urdf/anymal_c.urdf"},
    {"label": "Ant", "kind": "Quadruped", "file": "xml/ant.xml"},
    {"label": "Humanoid", "kind": "Humanoid", "file": "xml/humanoid.xml"},
    {"label": "Walker", "kind": "Biped, in a plane", "file": "xml/walker.xml"},
]  # fmt: skip

# Robots from the Genesis Forge examples, which Genesis doesn't have. In the repo, models/ links
# to the examples' own folders, and a built wheel holds copies of them. Only add a model whose
# license allows that, with its LICENSE file in the folder.
BUNDLED_DIR = Path(__file__).parent / "models"
BUNDLED = [
    {"id": "berkeley_humanoid", "label": "Berkeley Humanoid", "kind": "Humanoid", "file": "berkeley_humanoid.xml"},
]  # fmt: skip

# Where a robot that comes with the studio is copied to, in the workspace
BUNDLED_COPIES = "robots"

ROBOT_SUFFIXES = (".urdf", ".xml", ".mjcf")
# How much of an XML file to read when looking for its <mujoco> tag, which is near the top
MJCF_TAG_SEARCH_CHARS = 4096
# How many folders deep to look for robot files in the workspace
ROBOT_SEARCH_DEPTH = 6

# The folders an MJCF keeps its meshes and textures in, like meshdir="assets"
ASSET_FOLDER = re.compile(r"\b(?:meshdir|texturedir|assetdir)=[\"']([^\"']+)")
# The files a URDF or MJCF names, like filename="hip.stl"
FILE_REFERENCE = re.compile(r"\bfile(?:name)?=[\"']([^\"']+)")
PACKAGE_PREFIX = "package://"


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
        is_robot_model = path.suffix.lower() in ROBOT_SUFFIXES
        if not is_robot_model:
            # A mesh or a texture, which names no other files
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for name in ASSET_FOLDER.findall(text):
            folders.add(file.resolve().parent / name)
        for name in FILE_REFERENCE.findall(text):
            to_read += _referenced_files(name, folders)
    return sorted(found)


def _referenced_files(name: str, folders: set[Path]) -> list[Path]:
    """
    The files that ``name``, written in a robot file, can refer to.

    A URDF's ``package://robot/meshes/hip.stl`` starts from the package's folder. That's one of
    the folders above the URDF, so the file is looked for in all of them.

    Args:
        name: The file's name, as the robot file has it.
        folders: The folders that names in the robot file are relative to.
    """
    is_in_package = name.startswith(PACKAGE_PREFIX)
    if is_in_package:
        package, _, rest = name.removeprefix(PACKAGE_PREFIX).partition("/")
        above: set[Path] = set()
        for folder in folders:
            above.update((folder, *folder.parents))
        candidates = [folder / package / rest for folder in above]
        candidates += [folder / rest for folder in above]
    else:
        candidates = [folder / name for folder in folders]
    return [path.resolve() for path in candidates if path.is_file()]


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

    @staticmethod
    def morph_of(path: Path | str) -> str:
        """The Genesis morph that loads a robot file, by the file's name."""
        is_urdf = str(path).lower().endswith(".urdf")
        return "URDF" if is_urdf else "MJCF"

    @staticmethod
    def is_robot_file(path: Path) -> bool:
        """A URDF, or an XML file that's MJCF rather than, say, a launch file."""
        suffix = path.suffix.lower()
        if suffix == ".urdf":
            return True
        if suffix not in ROBOT_SUFFIXES:
            return False
        try:
            with path.open(encoding="utf-8", errors="replace") as file:
                return "<mujoco" in file.read(MJCF_TAG_SEARCH_CHARS)
        except OSError:
            return False

    @classmethod
    def built_in(cls) -> list[dict]:
        """The hand-picked robots, without any this version of Genesis doesn't have."""
        from genesis.utils.misc import get_assets_dir

        assets = Path(get_assets_dir())
        return [
            {**robot, "morph": cls.morph_of(robot["file"])}
            for robot in BUILT_IN
            if (assets / robot["file"]).is_file()
        ]

    @classmethod
    def bundled(cls) -> list[dict]:
        """The robots that come with the studio. Picking one copies it into the workspace first."""
        return [
            {
                "id": robot["id"],
                "label": robot["label"],
                "kind": robot["kind"],
                "morph": cls.morph_of(robot["file"]),
            }
            for robot in BUNDLED
        ]

    def spec_path(self, file: Path) -> str:
        """
        How a spec refers to ``file``. The path is relative to the spec's folder when both are in
        the workspace, or both in the checkout, so the spec still works when that folder is moved.
        Otherwise it's absolute. Either way it has forward slashes, which work on every system.
        """
        file = file.resolve()
        for base in (self.workspace.root, self.workspace.repo_root):
            if base is None:
                continue
            holds_both = file.is_relative_to(base) and self.spec_dir.is_relative_to(
                base
            )
            if holds_both:
                return Path(os.path.relpath(file, self.spec_dir)).as_posix()
        return file.as_posix()

    def choices(self) -> dict:
        """Every robot offered for the spec: Genesis's, the studio's and the workspace's."""
        return {
            "built_in": self.built_in(),
            "bundled": self.bundled(),
            "workspace": self.in_workspace(),
        }

    def add_bundled(self, robot_id: str) -> dict:
        """
        Copy a robot that comes with the studio into the workspace, unless it's there already, and
        say how the spec refers to it. With a copy, the spec keeps working when the studio is
        upgraded or the workspace moves to another computer.

        Raises:
            KeyError: If no robot that comes with the studio has this id.
        """
        robot = next((robot for robot in BUNDLED if robot["id"] == robot_id), None)
        if robot is None:
            raise KeyError(f"no robot '{robot_id}' comes with the studio")
        folder = self.workspace.root / BUNDLED_COPIES / robot_id
        already_copied = folder.exists()
        if not already_copied:
            shutil.copytree(BUNDLED_DIR / robot_id, folder)
        file = folder / robot["file"]
        return {"file": self.spec_path(file), "morph": self.morph_of(file)}

    def in_workspace(self) -> list[dict]:
        """The robot files under the workspace's folders, like an example's own URDF."""
        found: dict[Path, dict] = {}
        for root in self.workspace.search_roots:
            for path in walk(root, ROBOT_SEARCH_DEPTH, ROBOT_SUFFIXES):
                is_new_robot = (
                    path.is_file() and path not in found and self.is_robot_file(path)
                )
                if is_new_robot:
                    found[path] = {
                        "label": path.name,
                        "where": self.workspace.label(path.parent),
                        "file": self.spec_path(path),
                        "morph": self.morph_of(path),
                    }
        return sorted(
            found.values(), key=lambda robot: (robot["where"], robot["label"])
        )

    def folder(self, path: Path | None) -> dict:
        """A folder's subfolders and robot files, for browsing to one. The spec's folder by default."""
        folder = (path or self.spec_dir).expanduser().resolve()
        is_folder = folder.is_dir()
        if not is_folder:
            raise NotADirectoryError(f"{folder} isn't a folder")
        children = visible_children(folder)
        robots = [
            {
                "name": child.name,
                "file": self.spec_path(child),
                "morph": self.morph_of(child),
            }
            for child in children
            if not child.is_dir() and self.is_robot_file(child)
        ]
        return {**folder_info(folder, children), "robots": robots}
