"""
Your own MDP functions, written in the studio: Python modules next to a spec.

A spec's training runs in its folder, so a module there is imported by name, the same as one
listed in the spec's ``imports``. Python keeps a module once it's imported, so after a module
changes, it's forgotten wherever it was imported, and the next import reads the file again.
"""

from __future__ import annotations

import importlib.util
import re
import sys
import traceback
from pathlib import Path

from genesis_forge.spec.registry import BUILTIN_FUNCTION_MODULES

from .files import FileChangedError, revision, write_text

MODULE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class CodeError(Exception):
    """A module that can't be written, like one named after a module that exists elsewhere."""


def forget_modules(folder: Path) -> list[str]:
    """
    Forget the modules imported from ``folder``, so importing them again reads their files.

    Returns:
        The names of the modules forgotten.
    """
    folder = folder.resolve()
    forgotten = []
    for name, module in list(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if file and Path(file).resolve().parent == folder:
            del sys.modules[name]
            forgotten.append(name)
    importlib.invalidate_caches()
    return forgotten


def error_report(error: BaseException, file: Path) -> dict:
    """
    An error in a module, as the editor shows it: the message, and the line in ``file`` it
    happened on, when it happened there.
    """
    line = None
    if (
        isinstance(error, SyntaxError)
        and error.filename
        and Path(error.filename) == file
    ):
        line = error.lineno
    else:
        # The innermost frame in the module, since an error raised in Genesis or torch is
        # still caused by a line of yours
        for frame in traceback.extract_tb(error.__traceback__):
            if Path(frame.filename).resolve() == file.resolve():
                line = frame.lineno
    message = (
        f"SyntaxError: {error.msg}"
        if isinstance(error, SyntaxError)
        else f"{type(error).__name__}: {error}"
    )
    return {"message": message, "line": line}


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
        if not MODULE_NAME.fullmatch(module):
            raise CodeError(
                f"'{module}' isn't a module name: use letters, digits and _"
            )
        return self.folder / f"{module}.py"

    def read(self, module: str) -> str | None:
        path = self.path(module)
        return path.read_text() if path.exists() else None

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
            CodeError: If ``module`` is named like a built-in MDP module, or is new here but
                is the name of a module that exists elsewhere, which one of the two would hide.
        """
        path = self.path(module)
        # A spec names the built-in functions by these, so a module of yours can't have them
        if module in BUILTIN_FUNCTION_MODULES:
            raise CodeError(
                f"'{module}' is the name of a built-in MDP module; pick another name"
            )
        if not path.exists():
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
