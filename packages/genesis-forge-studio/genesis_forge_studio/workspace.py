"""Finding the experiments a studio can run."""

from __future__ import annotations

import importlib.machinery
import json
import os
import re
import shutil
import tempfile
from collections.abc import Collection, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from genesis_forge.spec import Spec, SpecError
from genesis_forge.spec.project import copy_module, own_files
from genesis_forge.spec.schema import TrainingSpec

from .files import write_text

ExperimentKind = Literal["code", "spec"]

# Folders that are never experiments, and are slow to walk
SKIP_DIRS = {
    ".git",
    ".venv",
    "node_modules",
    "logs",
    ".studio",
    "__pycache__",
    "dist",
    "site",
}

# How many files to look through for Python code. A folder with more counts as having some.
MAX_FILES_SEARCHED = 20_000

# How many folders deep to look for experiments
EXPERIMENT_SEARCH_DEPTH = 3

# The arguments the studio passes to a code experiment's train.py
CODE_TRAIN_ARGS = ("--num_envs", "--max_iterations", "--device", "--exp_name")
# A train.py's call to genesis_forge.training.train_parser, which adds all of those arguments
TRAIN_PARSER_CALL = re.compile(r"\btrain_parser\(([^)]*)\)")
# The num_envs that train_parser uses when the call doesn't give one
TRAIN_PARSER_NUM_ENVS = 4096

TEMPLATES = Path(__file__).parent / "templates"
# A new spec to fill in: Genesis's Go2 on flat ground. The actuators drive every joint, and each
# reset puts the robot back where it started. It has no action manager, and its observations,
# rewards and terminations are empty.
BLANK_SPEC = TEMPLATES / "blank.json"
# Finished specs that a new one can start from. The studio shows each by the "name" in its file.
EXAMPLES_DIR = TEMPLATES / "examples"
# Robot models that come with the studio, each in a folder named by its id
BUNDLED_DIR = Path(__file__).resolve().parent / "models"
# Where a robot that comes with the studio is copied to, in the workspace
BUNDLED_COPIES = "robots"
# What an example's id starts with, which tells it apart from a spec experiment's id
EXAMPLE_PREFIX = "example:"


def training_defaults() -> dict[str, int]:
    """How much a run trains when its experiment doesn't say."""
    return {
        "num_envs": TrainingSpec.num_envs,
        "max_iterations": TrainingSpec.max_iterations,
    }


@dataclass
class Experiment:
    """Something that can be trained: a code folder, or a spec file."""

    id: str
    kind: ExperimentKind
    name: str
    #: The code folder, or the spec file
    path: Path
    #: Why the studio can't run it, if it can't
    unsupported: str | None = None
    # What a run starts with when it isn't given its own num_envs and max_iterations
    defaults: dict[str, int] = field(default_factory=training_defaults)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "name": self.name,
            "path": str(self.path),
            "unsupported": self.unsupported,
            "defaults": self.defaults,
        }


def spec_json(data: dict) -> str:
    """
    A spec as the studio writes it: indented, with lists of plain values like ``[0, 0, 0.4]``
    kept on one line, so the file stays as readable as one written by hand.
    """

    def formatted(value: Any, indent: str) -> str:
        inner = indent + "  "
        if isinstance(value, dict) and value:
            lines = [
                f"{inner}{json.dumps(key)}: {formatted(item, inner)}"
                for key, item in value.items()
            ]
            return "{\n" + ",\n".join(lines) + f"\n{indent}}}"
        is_nested_list = isinstance(value, list) and any(
            isinstance(item, (dict, list)) for item in value
        )
        if is_nested_list:
            lines = [inner + formatted(item, inner) for item in value]
            return "[\n" + ",\n".join(lines) + f"\n{indent}]"
        return json.dumps(value)

    return formatted(data, "") + "\n"


def complete_spec(data: dict) -> dict:
    """
    A spec with its missing sections filled in with their defaults, which the builder needs. A
    spec written by hand can leave out most sections.

    Raises:
        SpecError: If it can't be read as a spec.
    """
    return Spec.from_dict(data).to_dict()


class Workspace:
    """
    The folder a studio works in, and the experiments it can see.

    Args:
        root: The workspace folder. Studio state is kept in ``<root>/.studio/``.
        extra_roots: Other folders to look for experiments in, like a checkout's ``examples/``.
    """

    def __init__(self, root: Path, extra_roots: list[Path] | None = None):
        self.root = root.resolve()
        self.state_dir = self.root / ".studio"
        self.search_roots = [
            self.root,
            *(extra_root.resolve() for extra_root in extra_roots or []),
        ]
        self.repo_root = self.find_repo_root(self.root)

    @staticmethod
    def find_repo_root(start: Path) -> Path | None:
        """The Genesis Forge checkout ``start`` is in, if it is in one."""
        for folder in [start, *start.parents]:
            is_checkout = (
                folder / "packages" / "genesis-forge" / "pyproject.toml"
            ).exists()
            if is_checkout:
                return folder
        return None

    @classmethod
    def open(cls, root: Path) -> Workspace:
        """A workspace for ``root``, which also has the checkout's examples when it's in one."""
        repo_root = cls.find_repo_root(root.resolve())
        if repo_root is None:
            return cls(root)
        examples = repo_root / "examples"
        has_examples = examples.is_dir()
        return cls(root, [examples] if has_examples else [])

    def experiments(self) -> list[Experiment]:
        """Every experiment in the workspace and its extra folders, by name."""
        found: dict[str, Experiment] = {}
        for search_root in self.search_roots:
            for path in walk(search_root, EXPERIMENT_SEARCH_DEPTH):
                experiment = self._experiment_at(path)
                if experiment is not None:
                    found.setdefault(experiment.id, experiment)
        return sorted(
            found.values(),
            key=lambda experiment: (experiment.name.lower(), experiment.kind),
        )

    def _experiment_at(self, path: Path) -> Experiment | None:
        """The experiment a folder or file is, or None if it isn't one."""
        is_code_folder = (
            path.is_dir()
            and (path / "train.py").exists()
            and (path / "environment.py").exists()
        )
        if is_code_folder:
            return self._code_experiment(path)
        is_spec_name = path.name == "spec.json" or path.parent.name == "specs"
        if path.suffix == ".json" and is_spec_name:
            return self._spec_experiment(path)
        return None

    def runs_code(self) -> bool:
        """
        Whether anything here can run Python that doesn't come with the studio: a code
        experiment, a file a spec could import, or a spec that names code by its path.
        """
        for experiment in self.experiments():
            if experiment.kind == "code":
                return True
            has_modules = self._holds_python(experiment.path.parent)
            if has_modules:
                return True
            has_code_paths = self.names_code(experiment.path)
            if has_code_paths:
                return True
        return False

    @staticmethod
    def _holds_python(folder: Path) -> bool:
        """
        Whether Python could import a file from ``folder`` or any folder in it. A folder with too many
        files to look through counts as one that does.
        """
        suffixes = tuple(importlib.machinery.all_suffixes())
        searched = 0
        for _, folders, files in os.walk(folder, followlinks=True):
            # A module's name can't have a "." in it, so a folder like .git can't be imported from
            folders[:] = [name for name in folders if "." not in name]
            has_python = any(name.endswith(suffixes) for name in files)
            if has_python:
                return True
            searched += len(files) + len(folders)
            if searched > MAX_FILES_SEARCHED:
                return True
        return False

    @staticmethod
    def names_code(spec_path: Path) -> bool:
        """
        Whether a spec names Python by its path: in its ``imports``, a ``$code`` value, or a
        ``class_name`` that rsl_rl would import, like ``my_package.models:MyActor``.
        """

        def holds_code_path(value: Any) -> bool:
            if isinstance(value, list):
                return any(holds_code_path(item) for item in value)
            if not isinstance(value, dict):
                return False
            class_name = str(value.get("class_name", ""))
            is_path = "." in class_name or ":" in class_name
            if "$code" in value or is_path:
                return True
            return any(holds_code_path(item) for item in value.values())

        try:
            data = json.loads(spec_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # A spec that can't be read can't be run
            return False
        return bool(data.get("imports")) or holds_code_path(data)

    def experiment(self, experiment_id: str) -> Experiment:
        """
        Raises:
            KeyError: If there's no such experiment.
        """
        for experiment in self.experiments():
            if experiment.id == experiment_id:
                return experiment
        raise KeyError(experiment_id)

    def examples(self) -> list[dict]:
        """
        The examples a new spec can start from, by the id :meth:`starting_point` takes: the ones
        that come with the studio, and those in the checkout the studio runs from, if it does.
        """
        examples = []
        for example_id, path in self._example_files().items():
            experiment = self._spec_experiment(path)
            # One in the checkout could be half edited
            is_usable = experiment is not None and experiment.unsupported is None
            if is_usable:
                examples.append(
                    {"id": example_id, "name": experiment.name, "path": str(path)}
                )
        return examples

    def _example_files(self) -> dict[str, Path]:
        """Each example's spec, by its id."""
        files = {path.stem: path for path in sorted(EXAMPLES_DIR.glob("*.json"))}
        # Some of these can't come with the studio, because of their robot's license
        checkout = self.find_repo_root(Path(__file__).resolve().parent)
        if checkout is not None:
            for path in sorted(checkout.glob("examples/*/spec.json")):
                files[path.parent.name] = path
            # The studio's own Go2 example already covers this one
            files.pop("basic", None)
        return {f"{EXAMPLE_PREFIX}{name}": path for name, path in files.items()}

    def starting_point(self, start_from: str | None) -> Path:
        """
        The file a new spec is a copy of.

        Args:
            start_from: ``None`` or ``"blank"`` for a blank spec, an example's id from
                :meth:`examples`, or a spec experiment's id.

        Raises:
            KeyError: If there's no such example or spec.
        """
        if not start_from or start_from == "blank":
            return BLANK_SPEC
        example = self._example_files().get(start_from)
        if example is not None:
            return example
        experiment = self.experiment(start_from)
        if experiment.kind != "spec":
            raise KeyError(start_from)
        return experiment.path

    def create_spec(
        self,
        name: str,
        source: Path | None = None,
        ids_with_runs: Collection[str] = (),
    ) -> Experiment:
        """
        Write a new spec to ``<workspace>/specs/``, as a copy of ``source`` or a blank one,
        and return it as an experiment. The copy uses the same robot file as ``source``, unless
        that robot comes with the studio, which is copied into the workspace. It also gets its own
        copy of the Python modules that ``source`` imports from its folder.

        Args:
            name: The spec's name, which its file is named after.
            source: The spec to copy, or ``None`` for a blank one.
            ids_with_runs: The experiments that have runs. Runs that were kept when their spec
                was deleted would show up as the new spec's, so its file gets another name.

        Raises:
            FileExistsError: If a spec with that file name is already there, or a different
                module with the name of one that ``source`` imports.
            PermissionError: If a link would have it write or read outside the workspace. Copying
                doesn't need the person's trust, so the workspace could be anyone's.
        """
        source = (source or BLANK_SPEC).resolve()
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-.") or "spec"
        path = self.root / "specs" / f"{slug}.json"
        is_in_workspace = path.parent.resolve().is_relative_to(self.root)
        if not is_in_workspace:
            raise PermissionError("specs/ is a link to a folder outside the workspace")
        # Writing to a link whose file is missing would create that file, wherever it is
        is_taken = os.path.lexists(path)
        if is_taken:
            raise FileExistsError(f"{self.label(path)} already exists")
        path = self._path_without_runs(path, ids_with_runs)
        data = json.loads(source.read_text(encoding="utf-8"))
        data["name"] = name
        modules = {}
        is_moving = source.parent != path.parent
        if is_moving:
            modules = self._modules_to_copy(data, source.parent, path.parent)
            self._update_robot_path(data, source.parent, path.parent)

        path.parent.mkdir(parents=True, exist_ok=True)
        for module, target in modules.items():
            copy_module(module, target)
        write_text(path, spec_json(data))
        experiment = self._spec_experiment(path)
        assert experiment is not None
        return experiment

    def _path_without_runs(self, path: Path, ids_with_runs: Collection[str]) -> Path:
        """The path, or if an earlier spec there has runs, the first numbered one that's free."""
        candidate = path
        number = 2
        while True:
            is_free = not os.path.lexists(candidate)
            has_runs = f"spec:{self.label(candidate)}" in ids_with_runs
            if is_free and not has_runs:
                return candidate
            candidate = path.with_name(f"{path.stem}-{number}.json")
            number += 1

    def _modules_to_copy(
        self, data: dict, source_dir: Path, spec_dir: Path
    ) -> dict[Path, Path]:
        """
        The modules a spec in ``source_dir`` needs to work in ``spec_dir``, and where each one
        goes. One that's already there is left out.

        Raises:
            FileExistsError: If a different module with the same name is already there.
            PermissionError: If a module is a link to somewhere else, or has a link in it.
        """

        def check_links(module: Path) -> None:
            real_path = module.resolve()
            is_inside = any(
                real_path.is_relative_to(folder) for folder in (self.root, source_dir)
            )
            if not is_inside:
                raise PermissionError(
                    f"{module.name} is a link to outside the workspace"
                )
            has_link = any(path.is_symlink() for path in real_path.rglob("*"))
            if has_link:
                raise PermissionError(f"{module.name} has a link in it")

        try:
            modules = own_files(Spec.from_dict(data), source_dir, check_links)
        except SpecError:
            # The builder shows what's wrong with a spec that can't be read, so still copy it
            return {}
        to_copy = {}
        for module in modules:
            target = spec_dir / module.name
            clash = self._clash(module, target)
            if clash is not None:
                raise FileExistsError(
                    f"this experiment needs its own {module.name}, but a different "
                    f"{self.label(clash)} already exists"
                )
            is_there = target.exists()
            if not is_there:
                to_copy[module] = target
        return to_copy

    @classmethod
    def _clash(cls, module: Path, target: Path) -> Path | None:
        """What's in the way of copying ``module`` to ``target``, if anything is."""
        if module.is_dir():
            other = target.with_name(f"{target.name}.py")
            has_other = os.path.lexists(other)
        else:
            # Python imports a package before a file of the same name, but not a plain folder
            other = target.with_suffix("")
            has_other = (other / "__init__.py").exists()
        if has_other:
            return other
        is_taken = os.path.lexists(target)
        if not is_taken:
            return None
        # A link whose file is missing is in the way too
        is_same = target.exists() and cls._contents(module) == cls._contents(target)
        return None if is_same else target

    @staticmethod
    def _contents(module: Path) -> dict[str, bytes]:
        """What's in a module's file, or in each file of a package that a copy of it has."""
        files = module.rglob("*") if module.is_dir() else [module]
        return {
            file.relative_to(module).as_posix(): file.read_bytes()
            for file in files
            if file.is_file() and "__pycache__" not in file.parts
        }

    def _update_robot_path(self, data: dict, source_dir: Path, spec_dir: Path) -> None:
        """
        Point a spec that's moving to ``spec_dir`` at the robot file it used before, or at the
        workspace's copy of it when the robot comes with the studio.
        """
        scene = data.get("scene")
        robot = scene.get("robot") if isinstance(scene, dict) else None
        file = robot.get("file") if isinstance(robot, dict) else None
        if not isinstance(file, str) or Path(file).is_absolute():
            return
        robot_file = source_dir / file
        # A robot that comes with Genesis isn't in the spec's folder, and works from anywhere
        is_in_source_dir = robot_file.is_file()
        if not is_in_source_dir:
            return
        # A model's folder can be a link, so compare the paths without following it
        robot_file = Path(os.path.normpath(robot_file))
        is_bundled = robot_file.is_relative_to(BUNDLED_DIR)
        if is_bundled:
            robot_id, *rest = robot_file.relative_to(BUNDLED_DIR).parts
            robot_file = self.copy_bundled_robot(robot_id).joinpath(*rest)
        robot["file"] = self.path_in_spec(robot_file, spec_dir)

    def copy_bundled_robot(self, robot_id: str) -> Path:
        """
        Copy the folder of a robot that comes with the studio into the workspace, unless it's
        there already, and return the copy.

        Raises:
            PermissionError: If the workspace's robots folder is a link to somewhere else.
        """
        folder = self.root / BUNDLED_COPIES / robot_id
        is_in_workspace = folder.resolve().is_relative_to(self.root)
        if not is_in_workspace:
            raise PermissionError(
                f"{BUNDLED_COPIES}/ is a link to a folder outside the workspace"
            )
        already_copied = folder.exists()
        if not already_copied:
            self._copy_whole_folder(BUNDLED_DIR / robot_id, folder)
        return folder

    @staticmethod
    def _copy_whole_folder(source: Path, folder: Path) -> None:
        """
        Copy a folder all at once. The files go to a temporary folder first, which is then
        renamed, so a copy that's cut off is never taken for a finished one.
        """
        folder.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(dir=folder.parent, prefix=f".{folder.name}."))
        try:
            shutil.copytree(source, temporary, dirs_exist_ok=True)
            temporary.rename(folder)
        except BaseException as error:
            shutil.rmtree(temporary, ignore_errors=True)
            # Another request can have finished the same copy in the meantime
            is_there = folder.exists()
            if not isinstance(error, OSError) or not is_there:
                raise

    def path_in_spec(self, file: Path, spec_dir: Path) -> str:
        """
        How a spec in ``spec_dir`` refers to ``file``. The path is relative to the spec's folder
        when both are in the workspace, or both in the checkout, so the spec still works when that
        folder is moved. Otherwise it's absolute. Either way it has forward slashes, which work on
        every system.
        """
        file, spec_dir = file.resolve(), spec_dir.resolve()
        for base in (self.root, self.repo_root):
            if base is None:
                continue
            holds_both = file.is_relative_to(base) and spec_dir.is_relative_to(base)
            if holds_both:
                return Path(os.path.relpath(file, spec_dir)).as_posix()
        return file.as_posix()

    def code_folder(self, spec_path: Path, name: str) -> Path:
        """
        Where a spec's code goes by default: beside the spec's folder, named after the spec. A spec
        named "Animal" at ``specs/Animal.json`` goes to ``animal/``. The studio finds the project
        there, and lists it as an experiment.
        """
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "experiment"
        return spec_path.resolve().parent.parent / slug

    def shown_path(self, path: Path) -> str:
        """A path as typed into the studio: relative to the workspace when it's in it."""
        path = path.resolve()
        is_inside = path.is_relative_to(self.root)
        return path.relative_to(self.root).as_posix() if is_inside else str(path)

    def typed_path(self, typed: str) -> Path:
        """A path typed into the studio: relative to the workspace, unless it's absolute."""
        path = Path(typed).expanduser()
        # Joining an absolute path to the root gives the absolute path itself
        return (self.root / path).resolve()

    def label(self, path: Path) -> str:
        """
        A path as people would recognize it: relative to the workspace or the checkout, or
        starting at the extra folder it was found in (``examples/basic``). It has forward slashes on
        every system, since it's part of an experiment's id.
        """
        bases = [
            self.root,
            self.repo_root,
            *(root.parent for root in self.search_roots[1:]),
        ]
        for base in bases:
            is_inside = base is not None and path.is_relative_to(base)
            if is_inside:
                return path.relative_to(base).as_posix()
        return str(path)

    def _code_experiment(self, folder: Path) -> Experiment:
        source = (folder / "train.py").read_text(encoding="utf-8", errors="replace")
        parser_call = TRAIN_PARSER_CALL.search(source)
        defaults = training_defaults()
        if parser_call:
            missing = []
            defaults["num_envs"] = TRAIN_PARSER_NUM_ENVS
        else:
            missing = [arg for arg in CODE_TRAIN_ARGS if arg not in source]
        # Fill the launch form with the defaults in the project's train.py, if they're plain numbers
        for key in ("num_envs", "max_iterations"):
            if parser_call:
                # A keyword argument, like num_envs=4096
                default = re.search(rf"\b{key}=([\d_]+)", parser_call.group(1))
            else:
                # An argparse argument, like "--num_envs", type=int, default=4096)
                default = re.search(rf'"--{key}"[^)]*?default=([\d_]+)\s*[,)]', source)
            if default:
                defaults[key] = int(default.group(1).replace("_", ""))
        unsupported = None
        if missing:
            unsupported = f"train.py has no {', '.join(missing)} argument"
        return Experiment(
            id=f"code:{self.label(folder)}",
            kind="code",
            name=folder.name,
            path=folder,
            unsupported=unsupported,
            defaults=defaults,
        )

    def _spec_experiment(self, path: Path) -> Experiment | None:
        """The experiment for a JSON file, or None if the file isn't a spec."""
        experiment_id = f"spec:{self.label(path)}"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            # List it with what's wrong, so a typo made by hand doesn't make a spec vanish
            return Experiment(
                id=experiment_id,
                kind="spec",
                name=path.stem,
                path=path,
                unsupported=f"{path.name} couldn't be read: {error}",
            )
        # Other JSON files can sit in a specs/ folder too
        is_spec = (
            isinstance(data, dict) and "schema_version" in data and "scene" in data
        )
        if not is_spec:
            return None
        training = data.get("training")
        if not isinstance(training, dict):
            training = {}
        return Experiment(
            id=experiment_id,
            kind="spec",
            name=str(data.get("name") or path.parent.name),
            path=path,
            defaults={
                key: training.get(key, default)
                for key, default in training_defaults().items()
            },
        )


def is_hidden(name: str) -> bool:
    """Whether the studio leaves a file or folder with this name out of its lists."""
    return name.startswith(".") or name in SKIP_DIRS


def visible_children(folder: Path) -> list[Path]:
    """The files and folders in ``folder`` that the studio shows, by name."""
    children = sorted(folder.iterdir(), key=lambda child: child.name.lower())
    return [child for child in children if not is_hidden(child.name)]


def folder_info(folder: Path, children: list[Path]) -> dict:
    """
    A folder as the page's folder browser shows it.

    Args:
        folder: The folder.
        children: What's in it, from :func:`visible_children`.
    """
    # The root of the disk is its own parent
    has_parent = folder.parent != folder
    return {
        "path": str(folder),
        "parent": str(folder.parent) if has_parent else None,
        "home": str(Path.home()),
        "folders": [child.name for child in children if child.is_dir()],
    }


def walk(
    root: Path, max_depth: int, suffixes: tuple[str, ...] = (".json",)
) -> Iterator[Path]:
    """
    ``root`` and the folders under it, and the files in them with these suffixes. Hidden folders
    and SKIP_DIRS are left out.

    Args:
        root: The folder to start from.
        max_depth: How many folders below ``root`` to go.
        suffixes: The endings of the files to include, in lower case.
    """
    is_folder = root.is_dir()
    if not is_folder:
        return
    stack = [(root, 0)]
    while stack:
        folder, depth = stack.pop()
        try:
            children = sorted(folder.iterdir())
        except OSError:
            continue
        yield folder
        for child in children:
            is_folder = child.is_dir()
            is_wanted_file = not is_folder and child.suffix.lower() in suffixes
            if is_wanted_file:
                yield child
            can_enter = is_folder and depth < max_depth and not is_hidden(child.name)
            if can_enter:
                stack.append((child, depth + 1))
