"""
Your own MDP functions, written in the studio: Python modules next to a spec.

A spec's training runs in its folder, so a module there is imported by name, the same as one
listed in the spec's ``imports``. Python keeps a module once it's imported. After a module's file
changes, the studio removes the module from Python's list, so the next import reads the file again.
"""

from __future__ import annotations

import importlib.util
import re
import sys
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

from genesis_forge.spec.registry import BUILTIN_FUNCTION_MODULES

from .files import FileChangedError, revision, write_text

MODULE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class CodeError(Exception):
    """A module that can't be written, like one named after a module that exists elsewhere."""


def forget_modules(folder: Path) -> None:
    """
    Forget the modules and packages imported from ``folder``, so importing them again reads
    their files.
    """
    folder = folder.resolve()
    top_level = {
        name
        for name, module in sys.modules.items()
        if "." not in name and _imported_from(module, folder)
    }
    # A package's modules, like my_package.rewards, go with the package
    forgotten = [name for name in sys.modules if name.partition(".")[0] in top_level]
    for name in forgotten:
        del sys.modules[name]
    importlib.invalidate_caches()


def _imported_from(module: ModuleType, folder: Path) -> bool:
    """Whether a top-level module is a file in ``folder``, or a package there."""
    file = getattr(module, "__file__", None)
    if not file:
        return False
    path = Path(file).resolve()
    is_package = path.name == "__init__.py"
    # A package's file is inside the package's own folder
    module_folder = path.parent.parent if is_package else path.parent
    return module_folder == folder


def module_times(folder: Path) -> tuple[tuple[str, int], ...]:
    """When each module and package file in ``folder`` was last changed, to notice an edit."""
    files = set(folder.glob("*.py"))
    for package in folder.glob("*/__init__.py"):
        files.update(package.parent.rglob("*.py"))
    return tuple((str(file), file.stat().st_mtime_ns) for file in sorted(files))


@contextmanager
def importing_from(folder: Path) -> Iterator[None]:
    """
    Look for modules in ``folder`` first, as Python does for a script started there, which is
    how a spec is trained.
    """
    entry = str(folder)
    sys.path.insert(0, entry)
    try:
        yield
    finally:
        sys.path.remove(entry)


def error_report(error: BaseException, file: Path) -> dict:
    """
    An error in a module, as the editor shows it: the message, and the line in ``file`` it
    happened on, when it happened there.
    """
    if isinstance(error, SyntaxError):
        message = f"SyntaxError: {error.msg}"
    else:
        message = f"{type(error).__name__}: {error}"
    return {"message": message, "line": _error_line(error, file)}


def _error_line(error: BaseException, file: Path) -> int | None:
    """The line in ``file`` that caused an error, or None if no line there did."""
    if isinstance(error, SyntaxError) and error.filename:
        is_in_file = Path(error.filename) == file
        if is_in_file:
            return error.lineno
    # An error raised inside Genesis or torch is still caused by a line of yours. Frames go from
    # the outermost call to the innermost, so keep the last one that's in the file.
    line = None
    for frame in traceback.extract_tb(error.__traceback__):
        is_in_file = Path(frame.filename).resolve() == file.resolve()
        if is_in_file:
            line = frame.lineno
    return line


def function_module(function: dict) -> str:
    """The module in a function's tag: ``my_rewards`` for ``{"$fn": "my_rewards.stay_upright"}``."""
    name = str(function.get("$fn", ""))
    return name.rpartition(".")[0]


class CodeFiles:
    """
    The Python modules in a spec's folder.

    Args:
        folder: The spec's folder.
    """

    def __init__(self, folder: Path):
        self.folder = folder.resolve()

    def modules(self) -> list[str]:
        return sorted(
            path.stem
            for path in self.folder.glob("*.py")
            if MODULE_NAME.fullmatch(path.stem) and path.stem != "__init__"
        )

    def path(self, module: str) -> Path:
        """
        Raises:
            CodeError: If ``module`` isn't a plain module name.
        """
        is_module_name = MODULE_NAME.fullmatch(module) is not None
        if not is_module_name:
            raise CodeError(
                f"'{module}' isn't a module name: use letters, digits and _"
            )
        return self.folder / f"{module}.py"

    def read(self, module: str) -> str | None:
        """A module's code, or None if there's no such module yet."""
        path = self.path(module)
        exists = path.exists()
        return path.read_text(encoding="utf-8") if exists else None

    def write(self, module: str, source: str, based_on: str | None) -> None:
        """
        Save a module.

        Args:
            module: The module's name.
            source: Its new code.
            based_on: The :func:`~.files.revision` of the code that was edited, or None when
                the module is new.

        Raises:
            FileChangedError: If the module has changed since ``based_on``.
            CodeError: If ``module`` is named like a built-in MDP module, or if it's new and
                Python can already import another module with that name.
        """
        path = self.path(module)
        # A spec refers to built-in functions by these module names, so yours can't reuse them
        if module in BUILTIN_FUNCTION_MODULES:
            raise CodeError(
                f"'{module}' is the name of a built-in MDP module; pick another name"
            )
        is_new = not path.exists()
        if is_new:
            try:
                existing = importlib.util.find_spec(module)
            except (ImportError, ValueError):
                existing = None
            if existing is not None:
                raise CodeError(
                    f"there's already a module named '{module}'; pick another name"
                )
        current = self.read(module)
        current_revision = None if current is None else revision(current)
        if current_revision != based_on:
            raise FileChangedError(f"{path.name} was changed since you opened it")
        write_text(path, source)
