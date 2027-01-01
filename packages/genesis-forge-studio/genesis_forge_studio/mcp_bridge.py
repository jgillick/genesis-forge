"""
``gf-studio mcp``: connects an AI assistant to the studio, over stdin and stdout.

The assistant starts this with every session, whether or not it ends up using the studio. So it
stays small, and never imports Genesis. It finds the running studio when a tool is called, starts
one if there isn't one, and passes the call on to the studio's own MCP server.

Nothing here may print to stdout, since it carries the messages to the assistant.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import subprocess
import sys
import uuid
from pathlib import Path

import httpx
import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.types import (
    CallToolRequestParams,
    CallToolResult,
    ListToolsResult,
    TextContent,
    Tool,
)

from . import __version__
from .files import NEUTRAL_FOLDER, write_text
from .processes import python_env
from .running import (
    APP_NAME,
    RunningStudio,
    StudioNotStarted,
    StudioRegistry,
)

logger = logging.getLogger(__name__)

# How often to tell the studio that the assistant is still connected
CHECK_IN_SEC = 30
CONNECT_TIMEOUT_SEC = 30
# Importing Genesis can take a minute the first time
DESCRIBE_TIMEOUT_SEC = 300
# How much to show of the output of a process that failed
ERROR_LINES = 20


class BridgeError(Exception):
    """The studio can't be used. The message is for the assistant to read."""


class Bridge:
    """
    Passes an assistant's tool calls on to the studio.

    Args:
        workspace: Use the studio that has this workspace open, or None for the main studio.
    """

    def __init__(self, workspace: Path | None):
        self.workspace = workspace
        self.registry = StudioRegistry()
        #: What the studio calls this assistant, to know if it's still connected
        self.id = uuid.uuid4().hex
        #: The studio that was used last
        self._studio: RunningStudio | None = None
        #: Held while starting the studio, so calls made together start one between them
        self._starting = asyncio.Lock()

    async def run(self) -> None:
        """Serve the assistant until it disconnects."""
        described = await asyncio.to_thread(self._describe)
        tools = [Tool.model_validate(tool) for tool in described["tools"]]

        async def list_tools(context, params) -> ListToolsResult:
            return ListToolsResult(tools=tools)

        async def call_tool(context, params: CallToolRequestParams) -> CallToolResult:
            try:
                return await self._call(params.name, params.arguments or {})
            except BridgeError as error:
                message = TextContent(type="text", text=str(error))
                return CallToolResult(content=[message], is_error=True)

        server = Server(
            APP_NAME,
            version=__version__,
            title="Genesis Forge Studio",
            instructions=described["instructions"],
            on_list_tools=list_tools,
            on_call_tool=call_tool,
        )
        checking_in = asyncio.create_task(self._keep_checking_in())
        try:
            async with stdio_server() as (reader, writer):
                await server.run(reader, writer, server.create_initialization_options())
        finally:
            checking_in.cancel()
            await self._check_in("DELETE")

    """
    The tools
    """

    def _describe(self) -> dict:
        """
        The studio's instructions and tools. Listing them means importing Genesis, which takes
        several seconds, so they're kept until the tools' code changes.
        """
        folder = Path(__file__).parent
        sources = [folder / "mcp_server.py", *sorted(folder.glob("mcp_tools/*.py"))]
        digest = hashlib.sha256(__version__.encode())
        for source in sources:
            digest.update(source.read_bytes())
        version = digest.hexdigest()

        cache = self.registry.folder / "mcp_tools.cache"
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            cached = json.loads(cache.read_text(encoding="utf-8"))
            if cached["version"] == version:
                return cached["described"]

        described = self._list_tools()
        # Without the cache, the next session only takes longer to start
        with contextlib.suppress(OSError):
            cache.parent.mkdir(parents=True, exist_ok=True)
            write_text(cache, json.dumps({"version": version, "described": described}))
        return described

    @staticmethod
    def _list_tools() -> dict:
        """
        Raises:
            BridgeError: If the tools can't be listed, with the end of what was printed.
        """
        try:
            listed = subprocess.run(
                [sys.executable, "-m", f"{__package__}.mcp_server"],
                cwd=NEUTRAL_FOLDER,
                env=python_env(),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=DESCRIBE_TIMEOUT_SEC,
            )
        except subprocess.TimeoutExpired:
            minutes = DESCRIBE_TIMEOUT_SEC // 60
            raise BridgeError(
                f"Listing the studio's tools took longer than {minutes} minutes"
            ) from None
        # The lines before the result are what Genesis logged
        try:
            return json.loads(listed.stdout.splitlines()[-1])
        except (IndexError, ValueError):
            output = "\n".join(listed.stderr.splitlines()[-ERROR_LINES:])
            raise BridgeError(f"Couldn't list the studio's tools:\n{output}") from None

    async def _call(self, name: str, arguments: dict) -> CallToolResult:
        studio = await self._find_or_start()
        self._studio = studio
        await self._check_in("POST")
        # Checking a build or trying a function can take minutes, so wait as long as it takes. A
        # proxy set for the internet can't reach a studio on this computer.
        http_client = httpx2.AsyncClient(
            timeout=httpx2.Timeout(CONNECT_TIMEOUT_SEC, read=None), trust_env=False
        )
        try:
            async with http_client:
                transport = streamable_http_client(
                    f"{studio.url}/mcp",
                    http_client=http_client,
                    # A lost connection then ends this call, and not the bridge
                    keep_open_on_network_error=True,
                )
                async with Client(transport, validate_tool_results=False) as client:
                    result = await client.call_tool(name, arguments)
        except Exception as error:
            logger.exception("Couldn't call %s", name)
            raise BridgeError(
                f"Lost the connection to the studio while it ran {name}: {error}. It may have "
                "been closed. Calling a tool again starts it."
            ) from error
        if self.workspace is not None and name == "open_workspace":
            await self._follow(studio)
        return result

    async def _follow(self, studio: RunningStudio) -> None:
        """Go on using a studio that the assistant may have switched to another workspace."""
        studio = await asyncio.to_thread(RunningStudio.at, studio.url)
        if studio is not None and studio.workspace is not None:
            self.workspace = Path(studio.workspace)

    """
    The studio
    """

    async def _find_or_start(self) -> RunningStudio:
        async with self._starting:
            if self.workspace is not None:
                studio = await asyncio.to_thread(
                    self.registry.with_workspace, self.workspace
                )
                if studio is None:
                    raise BridgeError(
                        f"No studio has {self.workspace} open. Ask the person to open it with "
                        f"gf-studio --workspace {self.workspace}"
                    )
                return studio
            studio = await asyncio.to_thread(self.registry.main)
            if studio is not None:
                return studio
            try:
                return await asyncio.to_thread(
                    self.registry.start, "background.log", "--background"
                )
            except StudioNotStarted as error:
                raise BridgeError(str(error)) from None

    async def _keep_checking_in(self) -> None:
        while True:
            await asyncio.sleep(CHECK_IN_SEC)
            await self._check_in("POST")

    async def _check_in(self, method: str) -> None:
        """Tell the studio that the assistant is connected (POST), or that it left (DELETE)."""
        if self._studio is None:
            return
        url = f"{self._studio.url}/api/app/assistants/{self.id}"
        # If the studio has closed, the next tool call finds that out
        with contextlib.suppress(httpx.HTTPError):
            await asyncio.to_thread(RunningStudio.request, method, url)


def run_bridge(workspace: Path | None) -> None:
    try:
        asyncio.run(Bridge(workspace).run())
    except BridgeError as error:
        # The assistant keeps what's written here in its log
        print(error, file=sys.stderr)
        sys.exit(1)
