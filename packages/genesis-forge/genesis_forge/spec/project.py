"""
Writes a spec out as a project of plain Python, laid out like the ones in ``examples/``.

The project doesn't read the spec or import :mod:`genesis_forge.spec`. Its code builds the
scene and managers directly, the way you would write it by hand. Export a spec when you need
something JSON can't describe, then edit the code from there.

    from genesis_forge.spec import Spec, export

    export(Spec.from_file("specs/go2.json"), "specs/go2.json", "go2")
"""

from __future__ import annotations

import ast
import importlib.metadata
import json
import os
import re
import shutil
from collections.abc import Callable
from importlib import resources
from pathlib import Path
from string import Template
from typing import Any

import genesis_forge

from .codegen import EnvironmentWriter
from .layout import after, docstring_text, literal, wrap_json
from .refs import split_code_path, tag_of
from .registry import Registry
from .schema import Spec, SpecError
from .validation import require_valid


def project_files(
    spec: Spec,
    spec_dir: Path | None = None,
    out_dir: Path | None = None,
    registry: Registry | None = None,
) -> dict[str, str]:
    """
    The files of a project that trains ``spec``, by name: ``environment.py``, ``train.py``,
    ``eval.py`` and ``pyproject.toml``.

    Args:
        spec: The spec.
        spec_dir: The spec's folder. A robot file inside it is written relative to
                  ``out_dir``, because training runs in the project's folder.
        out_dir: Where the project will be written.
        registry: The catalog for the spec's imports, if it's been read already.

    Raises:
        SpecError: If the spec has problems. Code made from it would have them too.
    """
    registry = registry or Registry(spec.imports)
    require_valid(spec, registry)
    writer = EnvironmentWriter(spec, registry, spec_dir, out_dir)
    return {
        "environment.py": writer.write(),
        "train.py": _train_py(spec, writer.class_name),
        "eval.py": _eval_py(spec, writer.class_name),
        "pyproject.toml": _pyproject(spec, out_dir),
    }


def export(
    spec: Spec,
    spec_path: Path | str,
    out_dir: Path | str,
    overwrite: bool = False,
    registry: Registry | None = None,
) -> list[Path]:
    """
    Write the project for ``spec`` to ``out_dir``. If the spec imports modules from its own
    folder, they're copied into the project too.

    Args:
        spec: The spec.
        spec_path: The spec's file. Its folder has your own modules, and a robot file with a
                   relative path is found from there.
        out_dir: The folder to write to.
        overwrite: Whether to replace files already there.
        registry: The catalog for the spec's imports, if it's been read already.

    Returns:
        The files written.

    Raises:
        SpecError: If the spec has problems.
        FileExistsError: If a file to write is already there, and ``overwrite`` is False.
    """
    spec_dir = Path(spec_path).resolve().parent
    out_dir = Path(out_dir).resolve()
    texts = project_files(spec, spec_dir, out_dir, registry)
    # What to write to each path: text, or a file or folder to copy
    contents: dict[Path, str | Path] = {
        out_dir / name: text for name, text in texts.items()
    }
    for source in own_files(spec, spec_dir):
        target = out_dir / source.name
        if target in contents:
            raise SpecError(
                f"your module {source.name} has the name of a file the project writes; "
                "rename it",
                "imports",
            )
        # When the project is written to the spec's own folder, the module is already there
        is_already_there = source.resolve() == target
        if not is_already_there:
            contents[target] = source

    existing = sorted(str(path) for path in contents if path.exists())
    if existing and not overwrite:
        raise FileExistsError(f"already there: {', '.join(existing)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for path, content in contents.items():
        if isinstance(content, str):
            path.write_text(content, encoding="utf-8")
        else:
            copy_module(content, path)
    return list(contents)


def copy_module(source: Path, target: Path) -> None:
    """Copy a module's file, or a package's folder without its compiled files."""
    is_package = source.is_dir()
    if is_package:
        shutil.copytree(
            source,
            target,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    else:
        shutil.copyfile(source, target)


def _top_level_name(module_path: str) -> str:
    """The first part of a module's path, like ``my_pkg`` for ``my_pkg.rewards``."""
    return module_path.split(".")[0]


def _imported_by_spec(spec: Spec) -> set[str]:
    """
    The top-level names of the modules the spec uses, from its imports and its ``$code``
    values. Some may be installed packages, and others your own modules.
    """
    modules = {_top_level_name(path) for path in spec.imports}

    def walk(value: Any) -> None:
        tag = tag_of(value)
        if tag == "$code":
            # The studio also copies specs that have mistakes in them, like a number here
            if isinstance(value["$code"], str):
                module_path, _ = split_code_path(value["$code"])
                modules.add(_top_level_name(module_path))
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    for manager in spec.managers:
        walk(manager.args)
    return modules


def own_files(
    spec: Spec, spec_dir: Path, check: Callable[[Path], None] | None = None
) -> list[Path]:
    """
    The modules and packages in the spec's folder that the spec needs. These are the ones it
    imports, and the ones those import in turn.

    Args:
        spec: The spec.
        spec_dir: The spec's folder.
        check: Called with each file or folder before it's read. It can raise to stop there.
    """
    found: dict[str, Path] = {}
    to_find = _imported_by_spec(spec)
    while to_find:
        module = to_find.pop()
        # Anything else could be a path to another folder, like "/home/me" or ""
        is_module_name = module.isidentifier()
        if module in found or not is_module_name:
            continue
        file, folder = spec_dir / f"{module}.py", spec_dir / module
        # Python prefers a package to a file, and a file to a folder without an __init__.py,
        # which may only hold the robot's meshes
        is_package = (folder / "__init__.py").exists()
        for path in (folder, file) if is_package else (file, folder):
            is_in_spec_dir = path.exists()
            if is_in_spec_dir:
                if check is not None:
                    check(path)
                found[module] = path
                to_find |= _imported_by_file(path)
                break
    return [found[module] for module in sorted(found)]


def _imported_by_file(path: Path) -> set[str]:
    """
    The top-level names of the modules that a Python file imports. For a package's folder, the
    imports of every file in it.
    """
    modules: set[str] = set()
    is_package = path.is_dir()
    sources = path.rglob("*.py") if is_package else [path]
    for source in sources:
        try:
            tree = ast.parse(source.read_bytes())
        except SyntaxError:
            # Half-written code still belongs to the spec, but what it imports can't be read
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules |= {_top_level_name(alias.name) for alias in node.names}
            # A relative import, like `from . import x`, has a level above 0. It stays inside
            # the package, which is copied whole.
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                modules.add(_top_level_name(node.module))
    return modules


def _template(name: str) -> Template:
    """A template from ``templates/``, for one of the project's files."""
    path = resources.files(__package__).joinpath("templates", name)
    return Template(path.read_text(encoding="utf-8"))


def _slug(spec_name: str) -> str:
    """
    The spec's name with only lowercase letters, digits and dashes. The project and its log
    folder are named this.

    train.py deletes its log folder each time it starts. The spec's own name can't be used for
    the folder, because a name like ".." or an empty one would delete a different folder.
    """
    slug = re.sub(r"[^a-z0-9]+", "-", spec_name.lower())
    return slug.strip("-") or "experiment"


def _train_py(spec: Spec, env_class: str) -> str:
    training = spec.training
    cfg = wrap_json(training.cfg, 0, after("TRAINING_CFG = ", 0))
    video = ""
    if training.video is not None and spec.scene.camera is not None:
        video = _template("video.py.tmpl").substitute(
            every=training.video.every_n_iterations,
            length=literal(training.video.length_sec),
        )
    return _template("train.py.tmpl").substitute(
        env_class=env_class,
        title=docstring_text(spec.name),
        name=literal(_slug(spec.name)),
        num_envs=training.num_envs,
        max_iterations=training.max_iterations,
        cfg=cfg,
        steps=_steps_per_iteration(spec, "TRAINING_CFG"),
        video=video,
        wrappers="RslRlWrapper, VideoWrapper" if video else "RslRlWrapper",
    )


def _eval_py(spec: Spec, env_class: str) -> str:
    return _template("eval.py.tmpl").substitute(
        env_class=env_class,
        name=literal(_slug(spec.name)),
        steps=_steps_per_iteration(spec, "cfg"),
    )


def _steps_per_iteration(spec: Spec, cfg_name: str) -> str:
    """The steps in a training iteration, read from the config, which is named ``cfg_name``."""
    is_in_config = "num_steps_per_env" in spec.training.cfg
    if is_in_config:
        return f'{cfg_name}["num_steps_per_env"]'
    return str(spec.training.steps_per_iteration)


def _pyproject(spec: Spec, out_dir: Path | None) -> str:
    # JSON and TOML escape quotes and backslashes the same way, so JSON can write the string.
    # They escape emoji differently, so ensure_ascii=False leaves emoji as they are.
    description = json.dumps(
        f"Trains {spec.name}, written from its Genesis Forge spec.", ensure_ascii=False
    )
    text = _template("pyproject.toml.tmpl").substitute(
        name=_slug(spec.name),
        description=description,
        version=importlib.metadata.version("genesis-forge"),
        wandb='    "wandb",\n' if spec.training.logs_to_wandb else "",
    )
    if out_dir is None:
        return text

    # An installed genesis-forge has no pyproject.toml beside its package, but a checkout of
    # the repo does. The exported code may use changes in the checkout that aren't released
    # yet, so the project depends on the checkout's genesis-forge, like the examples do.
    package_dir = Path(genesis_forge.__file__).resolve().parents[1]
    is_checkout = (package_dir / "pyproject.toml").exists()
    if is_checkout:
        checkout_dir = package_dir.parents[1]
        # A project inside the checkout gets a relative path, so it still works if the
        # checkout moves
        is_inside_checkout = out_dir.is_relative_to(checkout_dir)
        dependency = package_dir
        if is_inside_checkout:
            dependency = Path(os.path.relpath(package_dir, out_dir))
        path = dependency.as_posix()
        text += f'\n[tool.uv.sources]\ngenesis-forge = {{ path = "{path}" }}\n'
    return text
