"""Lays out Python source the way ruff formats it."""

from __future__ import annotations

import json
from typing import Any

# Ruff's default line length
LINE_LENGTH = 88

# The spaces one level of indentation adds
INDENT = 4


def wrap(
    opening: str,
    items: list[str],
    closing: str,
    indent: int,
    column: int,
    is_tuple: bool = False,
) -> str:
    """
    Items in brackets, laid out the way ruff formats them. They go on one line if they fit.
    Otherwise each item goes on its own line, one level further in than ``indent``.

    Args:
        opening: The opening bracket, with any text before it, like ``"gs.Scene("``.
        items: The source of each item.
        closing: The closing bracket.
        indent: The indent of the line the brackets open on.
        column: Where on that line ``opening`` starts.
        is_tuple: Whether this is a tuple, which needs a comma after a single item.
    """
    single_item_comma = "," if is_tuple and len(items) == 1 else ""
    line = f"{opening}{', '.join(items)}{single_item_comma}{closing}"
    fits_on_line = "\n" not in line and fits(line, column)
    if fits_on_line:
        return line
    if not items:
        return f"{opening}{closing}"
    item_indent = " " * (indent + INDENT)
    item_lines = "".join(f"{item_indent}{item},\n" for item in items)
    return f"{opening}\n{item_lines}{' ' * indent}{closing}"


def wrap_json(value: Any, indent: int, column: int) -> str:
    """
    Plain JSON, like the training config, as Python source. ``indent`` and ``column`` say where
    it starts, as for :func:`wrap`.
    """
    item_indent = indent + INDENT
    if isinstance(value, dict):
        items = []
        for key, item in value.items():
            key_source = f"{literal(key)}: "
            item_column = after(key_source, item_indent)
            items.append(key_source + wrap_json(item, item_indent, item_column))
        return wrap("{", items, "}", indent, column)
    if isinstance(value, list):
        items = [wrap_json(item, item_indent, item_indent) for item in value]
        return wrap("[", items, "]", indent, column)
    return literal(value)


def literal(value: Any) -> str:
    """A plain JSON value as Python source, on one line. Strings get double quotes, like ruff's."""
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, tuple):
        items = ", ".join(literal(item) for item in value)
        return f"({items},)" if len(value) == 1 else f"({items})"
    if isinstance(value, list):
        items = ", ".join(literal(item) for item in value)
        return f"[{items}]"
    if isinstance(value, dict):
        items = ", ".join(
            f"{literal(key)}: {literal(item)}" for key, item in value.items()
        )
        return f"{{{items}}}"
    return repr(value)


def docstring_text(text: str) -> str:
    """Text to put in a docstring. Its quotes and backslashes are escaped."""
    return text.replace("\\", "\\\\").replace('"', '\\"')


def fits(source: str, column: int) -> bool:
    """Whether source that starts at ``column`` fits on its line, with a comma after it."""
    return column + len(source) + len(",") <= LINE_LENGTH


def after(prefix: str, indent: int) -> int:
    """The column a value starts at, after ``prefix`` on a line indented by ``indent``."""
    return indent + len(prefix)
