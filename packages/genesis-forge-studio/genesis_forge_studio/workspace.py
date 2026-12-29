"""Finding the experiments a studio can run."""

from __future__ import annotations

import importlib.machinery
import json
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from genesis_forge.spec import Spec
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
        """The examples a new spec can start from, by the id :meth:`starting_point` takes."""
        examples = []
        for path in sorted(EXAMPLES_DIR.glob("*.json")):
            spec = json.loads(path.read_text(encoding="utf-8"))
            examples.append(
                {"id": f"{EXAMPLE_PREFIX}{path.stem}", "name": spec["name"]}
            )
        return examples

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
        for example in self.examples():
            if example["id"] == start_from:
                file_stem = start_from.removeprefix(EXAMPLE_PREFIX)
                return EXAMPLES_DIR / f"{file_stem}.json"
        experiment = self.experiment(start_from)
        if experiment.kind != "spec":
            raise KeyError(start_from)
        return experiment.path

    def create_spec(self, name: str, source: Path | None = None) -> Experiment:
        """
        Write a new spec to ``<workspace>/specs/``, as a copy of ``source`` or a blank one,
        and return it as an experiment.

        Raises:
            FileExistsError: If a spec with that file name is already there.
        """
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-.") or "spec"
        path = self.root / "specs" / f"{slug}.json"
        is_taken = path.exists()
        if is_taken:
            raise FileExistsError(f"{self.label(path)} already exists")
        data = json.loads((source or BLANK_SPEC).read_text(encoding="utf-8"))
        data["name"] = name
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text(path, spec_json(data))
        experiment = self._spec_experiment(path)
        assert experiment is not None
        return experiment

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
