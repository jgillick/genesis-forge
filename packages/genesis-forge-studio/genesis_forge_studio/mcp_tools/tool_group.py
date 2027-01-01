"""Marking a class's methods as tools, and registering them with an MCP server."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from typing import Any, TypeVar

from fastapi import HTTPException
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from ..code import CodeError
from ..preview import PreviewError
from ..studio import Studio

# What each tool is marked as, so an assistant can ask the person before running some of them
#: The tool changes nothing
READ_ONLY = ToolAnnotations(readOnlyHint=True)
#: The tool adds something, or runs the workspace's own code, which can do anything
EDITS = ToolAnnotations(readOnlyHint=False, destructiveHint=False)
#: The tool replaces what's in a file, deletes one, or ends a run
DESTRUCTIVE = ToolAnnotations(readOnlyHint=False, destructiveHint=True)

# How the studio reports what went wrong
STUDIO_ERRORS = (HTTPException, CodeError, PreviewError)

# The attribute that marks a method as a tool, and holds its annotations
TOOL_MARK = "_tool_annotations"

Method = TypeVar("Method", bound=Callable)


def tool(annotations: ToolAnnotations) -> Callable[[Method], Method]:
    """
    Mark a :class:`ToolGroup` method as a tool. The method's name, parameters and docstring are
    what the assistant is told about the tool.
    """

    def mark(method: Method) -> Method:
        setattr(method, TOOL_MARK, annotations)
        return method

    return mark


class ToolGroup:
    """
    A group of tools, as methods marked with :func:`tool`.

    Args:
        studio: The studio the tools work on.
    """

    def __init__(self, studio: Studio):
        self.studio = studio

    def register(self, mcp: MCPServer) -> None:
        """Add the group's tools to an MCP server, in the order they're written."""
        for name, member in vars(type(self)).items():
            annotations = getattr(member, TOOL_MARK, None)
            if annotations is not None:
                function = self._with_readable_errors(getattr(self, name))
                mcp.tool(annotations=annotations)(function)

    @classmethod
    def _with_readable_errors(cls, method: Callable) -> Callable:
        """
        The method, raising the studio's own errors as ToolErrors. MCP hides any other exception
        behind a generic message, but shows a ToolError's message to the assistant.
        """
        is_async = inspect.iscoroutinefunction(method)
        if is_async:

            @functools.wraps(method)
            async def wrapper(*args: Any, **kwargs: Any) -> Any:
                try:
                    return await method(*args, **kwargs)
                except STUDIO_ERRORS as error:
                    raise cls._tool_error(error) from error

        else:

            @functools.wraps(method)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                try:
                    return method(*args, **kwargs)
                except STUDIO_ERRORS as error:
                    raise cls._tool_error(error) from error

        return wrapper

    @staticmethod
    def _tool_error(error: Exception) -> ToolError:
        message = error.detail if isinstance(error, HTTPException) else error
        return ToolError(str(message))
