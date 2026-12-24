"""
The studio's tools for AI assistants, as an MCP server at ``/mcp``.

An assistant like Claude Code connects to the running studio and works on the same
experiments you see in the browser: it reads and edits specs, searches the catalog of
functions, writes your own, checks the build, and starts and watches training runs. Every
tool calls the same code as the studio's own routes, so nothing here works differently.

The tools themselves are in ``mcp_tools/``.
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from .mcp_tools import TOOL_GROUPS
from .mcp_tools.instructions import INSTRUCTIONS
from .studio import Studio


def create_mcp_server(studio: Studio) -> MCPServer:
    """The MCP server for a studio, with its tools bound to it."""
    mcp = MCPServer(
        "genesis-forge-studio",
        title="Genesis Forge Studio",
        instructions=INSTRUCTIONS.strip(),
        # This sets the level for the whole process, not only MCP. At the default of INFO,
        # TensorBoard logs a line every time the studio reads a run's metrics.
        log_level="WARNING",
    )
    for tool_group in TOOL_GROUPS:
        tool_group(studio).register(mcp)
    return mcp
