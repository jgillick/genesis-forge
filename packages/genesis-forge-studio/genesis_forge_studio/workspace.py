"""Finding the experiments a studio can run."""

from __future__ import annotations

import importlib.machinery
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from genesis_forge.spec import Spec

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

# How many files :func:`holds_python` looks through before it takes a folder to hold some
MAX_FILES_SEARCHED = 20_000

# The arguments the studio passes to a code experiment's train.py
CODE_TRAIN_ARGS = ("--num_envs", "--max_iterations", "--device", "--exp_name")

TEMPLATES = Path(__file__).parent / "templates"
# A new spec to fill in: Genesis's Go2 on a plane. The actuators drive every joint, and each reset
# puts the robot back where it started. It has no action manager, and its observations, rewards
# and terminations are empty.
BLANK_SPEC = TEMPLATES / "blank.json"
# Specs a new one can start from that train as they are, each named by its own "name"
EXAMPLES_DIR = TEMPLATES / "examples"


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
    defaults: dict = field(default_factory=dict)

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
        nested = isinstance(value, list) and any(
            isinstance(item, (dict, list)) for item in value
        )
        if nested:
            lines = [inner + formatted(item, inner) for item in value]
            return "[\n" + ",\n".join(lines) + f"\n{indent}]"
        return json.dumps(value)

    return formatted(data, "") + "\n"


def complete_spec(data: dict) -> dict:
    """
    A spec with every section it leaves out filled in with its defaults, which is what the
    builder reads. One written by hand can leave out most of them.

    Raises:
        SpecError: If it can't be read as a spec.
    """
    return Spec.from_dict(data).to_dict()


def find_repo_root(start: Path) -> Path | None:
    """The Genesis Forge checkout ``start`` is in, if it is in one."""
    for folder in [start, *start.parents]:
        if (folder / "packages" / "genesis-forge" / "pyproject.toml").exists():
            return folder
    return None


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
        self.search_roots = [self.root, *[p.resolve() for p in extra_roots or []]]
        self.repo_root = find_repo_root(self.root)

    @classmethod
    def open(cls, root: Path) -> Workspace:
        """A workspace for ``root``, which also has the checkout's examples when it's in one."""
        repo = find_repo_root(root.resolve())
        examples = repo / "examples" if repo is not None else None
        return cls(root, [examples] if examples and examples.is_dir() else [])

    def experiments(self) -> list[Experiment]:
        found: dict[str, Experiment] = {}
        for search_root in self.search_roots:
            for path in walk(search_root, max_depth=3):
                experiment = None
                if (
                    path.is_dir()
                    and (path / "train.py").exists()
                    and (path / "environment.py").exists()
                ):
                    experiment = self._code_experiment(path)
                elif path.suffix == ".json" and (
                    path.name == "spec.json" or path.parent.name == "specs"
                ):
                    experiment = self._spec_experiment(path)
                if experiment is not None:
                    found.setdefault(experiment.id, experiment)
        return sorted(found.values(), key=lambda e: (e.name.lower(), e.kind))

    def runs_code(self) -> bool:
        """
        Whether anything here can run Python that doesn't come with the studio: a code
        experiment, a file a spec could import, or a spec that names code by its path.
        """
        for experiment in self.experiments():
            if experiment.kind == "code":
                return True
            has_modules = holds_python(experiment.path.parent)
            if has_modules or names_code(experiment.path):
                return True
        return False

    def experiment(self, experiment_id: str) -> Experiment:
        for experiment in self.experiments():
            if experiment.id == experiment_id:
                return experiment
        raise KeyError(experiment_id)

    def examples(self) -> list[dict]:
        """The examples a new spec can start from, by the id :meth:`starting_point` takes."""
        return [
            {"id": f"example:{path.stem}", "name": json.loads(path.read_text())["name"]}
            for path in sorted(EXAMPLES_DIR.glob("*.json"))
        ]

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
                return EXAMPLES_DIR / f"{start_from.removeprefix('example:')}.json"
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
        if path.exists():
            raise FileExistsError(f"{self.label(path)} already exists")
        data = json.loads((source or BLANK_SPEC).read_text())
        data["name"] = name
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text(path, spec_json(data))
        experiment = self._spec_experiment(path)
        assert experiment is not None
        return experiment

    def code_folder(self, spec_path: Path, name: str) -> Path:
        """
        Where a spec's code goes by default: beside the spec's folder, named after the spec, so
        ``specs/Animal.json`` becomes ``animal/`` and ``examples/basic/spec.json``
        ``examples/go2-basic/``. Either way it's found as an experiment of its own.
        """
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "experiment"
        return spec_path.resolve().parent.parent / slug

    def shown_path(self, path: Path) -> str:
        """A path as typed into the studio: relative to the workspace when it's in it."""
        path = path.resolve()
        return (
            str(path.relative_to(self.root))
            if path.is_relative_to(self.root)
            else str(path)
        )

    def typed_path(self, typed: str) -> Path:
        """A path typed into the studio: relative to the workspace, unless it's absolute."""
        path = Path(typed).expanduser()
        return (path if path.is_absolute() else self.root / path).resolve()

    def label(self, path: Path) -> str:
        """
        A path as people would recognize it: relative to the workspace or the checkout, or
        starting at the extra folder it was found in (``examples/basic``).
        """
        bases = [
            self.root,
            self.repo_root,
            *(root.parent for root in self.search_roots[1:]),
        ]
        for base in bases:
            if base is not None and path.is_relative_to(base):
                return str(path.relative_to(base))
        return str(path)

    def _code_experiment(self, folder: Path) -> Experiment:
        source = (folder / "train.py").read_text(encoding="utf-8", errors="replace")
        # genesis_forge.training.train_parser adds every argument the studio passes
        parser_call = re.search(r"\btrain_parser\(([^)]*)\)", source)
        missing = [arg for arg in CODE_TRAIN_ARGS if arg not in source]
        if parser_call:
            missing = []
        defaults = {"num_envs": 4096} if parser_call else {}
        # Fill the launch form with the defaults in the project's train.py, if they're plain numbers
        for key in ("num_envs", "max_iterations"):
            if parser_call:
                match = re.search(rf"\b{key}=([\d_]+)", parser_call.group(1))
            else:
                match = re.search(rf'"--{key}"[^)]*?default=([\d_]+)\s*[,)]', source)
            if match:
                defaults[key] = int(match.group(1).replace("_", ""))
        return Experiment(
            id=f"code:{self.label(folder)}",
            kind="code",
            name=folder.name,
            path=folder,
            unsupported=f"train.py has no {', '.join(missing)} argument"
            if missing
            else None,
            defaults=defaults,
        )

    def _spec_experiment(self, path: Path) -> Experiment | None:
        experiment_id = f"spec:{self.label(path)}"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            # Listed with what's wrong, since a typo made by hand shouldn't make a spec vanish
            return Experiment(
                id=experiment_id,
                kind="spec",
                name=path.stem,
                path=path,
                unsupported=f"{path.name} couldn't be read: {e}",
            )
        # Other JSON files can sit in a specs/ folder too
        if (
            not isinstance(data, dict)
            or "schema_version" not in data
            or "scene" not in data
        ):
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
                key: training[key]
                for key in ("num_envs", "max_iterations")
                if key in training
            },
        )


def holds_python(folder: Path) -> bool:
    """
    Whether Python could import a file from ``folder`` or any folder in it. A folder with too many
    files to look through counts as one that does.
    """
    suffixes = tuple(importlib.machinery.all_suffixes())
    searched = 0
    for _, folders, files in os.walk(folder, followlinks=True):
        # A module's name can't have a "." in it, so a folder like .git can't be imported from
        folders[:] = [name for name in folders if "." not in name]
        if any(name.endswith(suffixes) for name in files):
            return True
        searched += len(files) + len(folders)
        if searched > MAX_FILES_SEARCHED:
            return True
    return False


def names_code(spec_path: Path) -> bool:
    """
    Whether a spec names Python by its path: in its ``imports``, a ``$code`` value, or a
    ``class_name`` that rsl_rl would import, like ``my_package.models:MyActor``.
    """

    def search(value: Any) -> bool:
        if isinstance(value, list):
            return any(search(item) for item in value)
        if not isinstance(value, dict):
            return False
        class_name = str(value.get("class_name", ""))
        is_path = "." in class_name or ":" in class_name
        if "$code" in value or is_path:
            return True
        return any(search(item) for item in value.values())

    try:
        data = json.loads(spec_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False  # it can't be read, so it can't be run
    return bool(data.get("imports")) or search(data)


def walk(root: Path, max_depth: int, suffixes: tuple[str, ...] = (".json",)):
    """The folders under ``root``, and the files in them with these suffixes, skipping SKIP_DIRS."""
    if not root.is_dir():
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
            if child.is_dir():
                if (
                    depth < max_depth
                    and child.name not in SKIP_DIRS
                    and not child.name.startswith(".")
                ):
                    stack.append((child, depth + 1))
            elif child.suffix.lower() in suffixes:
                yield child
