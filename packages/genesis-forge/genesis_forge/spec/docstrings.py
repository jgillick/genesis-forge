"""Reads descriptions, tags and deprecations from docstrings, for the catalog."""

from __future__ import annotations

import ast
import inspect
import re
import textwrap

# The last line of a docstring when it lists tags, like "Tags: posture, joints", after an
# empty line
_TAGS_LINE = re.compile(r"\n\s*\n\s*Tags:([^\n]*)\s*$")

# The word "deprecated" at the start of a docstring's paragraph, with or without a parenthesis
_DEPRECATED = re.compile(r"(?:\A|\n\s*\n)\s*\(?deprecated\b", re.IGNORECASE)

# The first line of an entry in an "Args:" section: "name: text" or "name (type): text"
_GOOGLE_ENTRY = re.compile(r"\s*(\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)$")

# The body of a numpydoc "Parameters" section, up to the next underlined heading or the end
_NUMPYDOC_SECTION = re.compile(
    r"^Parameters\n-+\n(.*?)(?=^\S[^\n]*\n-+\n|\Z)", re.DOTALL | re.MULTILINE
)

# The first line of an entry in a numpydoc "Parameters" section: "name : type"
_NUMPYDOC_ENTRY = re.compile(r"^(\w+)\s*:")

# The sentence in a numpydoc description that gives the default, like "Defaults to 0.5."
_DEFAULT_SENTENCE = re.compile(r"\s*Defaults to .+?\.(?=\s+[A-Z]|$)")


def first_paragraph(doc: str | None) -> str:
    if not doc:
        return ""
    return inspect.cleandoc(doc).split("\n\n")[0].strip()


def tags(doc: str | None) -> list[str]:
    """
    The tags in a docstring's last line, like ``Tags: posture, joints``.

    scripts/griffe_tags.py removes this line from the API docs, and has to look for it in
    the same place.
    """
    tags_line = _TAGS_LINE.search(inspect.cleandoc(doc or ""))
    if tags_line is None:
        return []
    names = [name.strip() for name in tags_line.group(1).split(",")]
    return [name for name in names if name]


def is_deprecated(doc: str | None) -> bool:
    """
    Whether the docstring of a class, parameter or config key says it's deprecated.

    Genesis Forge says so at the start of a paragraph, like "Deprecated. Pass ``entity``
    instead.", "Deprecated alias of ..." or "(deprecated) The probability ...".
    """
    return _DEPRECATED.search(doc or "") is not None


def parameter_docs_by_class(cls: type) -> dict[str, str]:
    """
    Each parameter's description, from the docstrings of the class and its base classes.

    Base classes are included because Genesis documents the options its sensors share, like
    ``noise``, on the base class that has them. Some classes document their arguments on
    ``__init__`` instead, so those docstrings are read too.
    """
    docs: dict[str, str] = {}
    # Base classes come first, so a class's own descriptions replace the ones it inherits
    for base in reversed(cls.__mro__):
        docs.update(_parameter_docs(base.__doc__))
        init = vars(base).get("__init__")
        docs.update(_parameter_docs(getattr(init, "__doc__", None)))
    return docs


def key_docs(config_class: type) -> dict[str, str]:
    """
    The docstrings of a TypedDict's keys. Each is the string on the line after its key. Python
    doesn't keep these strings, so they're read from the source code.
    """
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(config_class)))
    except (OSError, TypeError, SyntaxError):
        return {}
    class_definition = tree.body[0] if tree.body else None
    if not isinstance(class_definition, ast.ClassDef):
        return {}
    docs = {}
    statements = class_definition.body
    for statement, next_statement in zip(statements, statements[1:], strict=False):
        is_key = isinstance(statement, ast.AnnAssign) and isinstance(
            statement.target, ast.Name
        )
        is_docstring = (
            isinstance(next_statement, ast.Expr)
            and isinstance(next_statement.value, ast.Constant)
            and isinstance(next_statement.value.value, str)
        )
        if is_key and is_docstring:
            docs[statement.target.id] = inspect.cleandoc(next_statement.value.value)
    return docs


def _parameter_docs(doc: str | None) -> dict[str, str]:
    """
    Each parameter's description in a docstring. Genesis Forge writes them in a Google-style
    "Args:" section, and Genesis in a numpydoc "Parameters" section.
    """
    if not doc:
        return {}
    return _google_args(doc) or _numpydoc_parameters(doc)


def _google_args(doc: str) -> dict[str, str]:
    """
    Each parameter's description in an "Args:" section.

    An entry starts with ``name: text`` or ``name (type): text``. Every entry has the same
    indent as the first one. A line with any other indent continues the entry above it.
    """
    lines = inspect.cleandoc(doc).splitlines()
    stripped_lines = [line.strip() for line in lines]
    if "Args:" not in stripped_lines:
        return {}
    section_start = stripped_lines.index("Args:") + 1

    descriptions: dict[str, list[str]] = {}
    name = None
    entry_indent = None
    for line in lines[section_start:]:
        text = line.strip()
        if not text:
            continue
        indent = len(line) - len(line.lstrip())
        # A line with no indent is after the section, like "Example::"
        if indent == 0:
            break
        entry = _GOOGLE_ENTRY.match(line)
        if entry and entry_indent in (None, indent):
            entry_indent = indent
            name = entry.group(1)
            descriptions[name] = [entry.group(2)]
        elif name:
            descriptions[name].append(text)
    return {name: " ".join(texts).strip() for name, texts in descriptions.items()}


def _numpydoc_parameters(doc: str) -> dict[str, str]:
    """
    Each parameter's description in a numpydoc "Parameters" section. The sentence that gives
    the default is removed, because the studio shows the default separately.
    """
    section = _NUMPYDOC_SECTION.search(inspect.cleandoc(doc))
    if section is None:
        return {}
    descriptions: dict[str, list[str]] = {}
    name = None
    for line in section.group(1).splitlines():
        text = line.strip()
        entry = _NUMPYDOC_ENTRY.match(line)
        if entry:
            name = entry.group(1)
            descriptions[name] = []
        elif name and text:
            descriptions[name].append(text)

    docs = {}
    for name, texts in descriptions.items():
        description = " ".join(texts)
        docs[name] = _DEFAULT_SENTENCE.sub("", description).strip()
    return docs
