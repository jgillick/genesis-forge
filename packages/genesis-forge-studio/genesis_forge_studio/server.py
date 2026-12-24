"""The studio's web server: the API, the MCP server, the TensorBoard proxy, and the frontend."""

from __future__ import annotations

from collections.abc import Collection
from contextlib import asynccontextmanager
from pathlib import Path
from types import FrameType
from urllib.parse import unquote, urlsplit

import uvicorn
from fastapi import Depends, FastAPI, Request
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
)
from fastapi.staticfiles import StaticFiles
from mcp.server.transport_security import TransportSecuritySettings

from .mcp_server import create_mcp_server
from .preview import PreviewError
from .routes import code, robot, runs, specs, workspaces
from .settings import Settings
from .studio import Studio
from .tensorboard import PATH_PREFIX
from .workspace import Workspace

STATIC_DIR = Path(__file__).parent / "static"

# Where the page says which workspace it shows. See Studio.check_workspace.
WORKSPACE_HEADER = "x-studio-workspace"

# How long open connections get to finish when the studio is stopped
SHUTDOWN_TIMEOUT_SEC = 5

LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")


def create_app(
    workspace: Workspace | None,
    allowed_hosts: Collection[str] = LOOPBACK_HOSTS,
    settings: Settings | None = None,
) -> FastAPI:
    """
    The studio's app.

    Args:
        workspace: Where its experiments are, or ``None`` to ask for a workspace in the browser.
        allowed_hosts: The names it answers to, without ports. ``*`` answers to any.
        settings: Where the workspaces opened are remembered. Defaults to the user's settings.
    """
    studio = Studio(workspace, settings or Settings())
    mcp = create_mcp_server(studio)
    mcp_app = mcp.streamable_http_app(
        streamable_http_path="/mcp",
        # The same_site_only middleware below already checks the host and origin of every
        # request, against the names this studio was told to answer to
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=False
        ),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        studio.start()
        async with mcp.session_manager.run():
            yield
        await studio.shutdown()

    app = FastAPI(title="Genesis Forge Studio", lifespan=lifespan)
    app.state.studio = studio

    @app.middleware("http")
    async def same_site_only(request: Request, call_next):
        """
        Refuse requests from other sites, since the API runs code. A page elsewhere can reach
        a local port, by sending requests to it or by pointing its own name at 127.0.0.1, but
        not with both this server's name and an origin of its own.
        """
        host = urlsplit(f"//{request.headers.get('host', '')}").hostname
        if host not in allowed_hosts and "*" not in allowed_hosts:
            return PlainTextResponse(f"The studio doesn't answer to {host}", 400)
        # Browsers send the page's origin with every request it makes to another site
        origin = request.headers.get("origin")
        if origin is not None and urlsplit(origin).hostname not in (
            *LOOPBACK_HOSTS,
            host,
        ):
            return PlainTextResponse(f"Requests from {origin} aren't allowed", 403)
        return await call_next(request)

    def same_workspace(request: Request) -> None:
        # The page percent-encodes the path, since a header can only hold plain ASCII
        sent = request.headers.get(WORKSPACE_HEADER)
        studio.check_workspace(None if sent is None else unquote(sent))

    app.include_router(workspaces.router)
    for module in (runs, specs, robot, code):
        app.include_router(module.router, dependencies=[Depends(same_workspace)])

    @app.exception_handler(PreviewError)
    async def preview_failed(request: Request, error: PreviewError):
        # Genesis couldn't build what was asked for, which the spec is most likely to blame for
        return JSONResponse({"detail": str(error)}, status_code=422)

    # The tools for AI assistants, like Claude Code. See mcp_server.py.
    app.router.routes.extend(mcp_app.routes)

    """
    TensorBoard
    """

    @app.get(PATH_PREFIX, include_in_schema=False)
    def tensorboard_root():
        return RedirectResponse(f"{PATH_PREFIX}/")

    @app.api_route(
        f"{PATH_PREFIX}/{{path:path}}",
        methods=["GET", "POST", "PUT", "DELETE", "HEAD"],
        include_in_schema=False,
    )
    async def tensorboard_proxy(request: Request, path: str):
        return await studio.tensorboard.forward(request, path)

    """
    The frontend, last, since every path the routes above don't take is a page of it
    """

    if (STATIC_DIR / "index.html").exists():
        app.mount(
            "/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="assets"
        )

        @app.get("/{path:path}", include_in_schema=False)
        def frontend(path: str):
            candidate = (STATIC_DIR / path).resolve()
            if path and candidate.is_file() and candidate.is_relative_to(STATIC_DIR):
                return FileResponse(candidate)
            return FileResponse(STATIC_DIR / "index.html")

    else:

        @app.get("/", include_in_schema=False)
        def frontend_missing():
            return HTMLResponse(
                "<h1>Genesis Forge Studio</h1><p>The frontend isn't built. Run "
                "<code>just studio</code>, or <code>just studio-dev</code> to develop it.</p>",
                status_code=503,
            )

    return app


class _Server(uvicorn.Server):
    """A web server that tells the studio when Ctrl+C is pressed."""

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        if not self.should_exit:
            print("Stopping the studio, and its run if one is training…")
        self.config.app.state.studio.closing = True
        super().handle_exit(sig, frame)


def serve(app: FastAPI, host: str, port: int) -> None:
    """Serve the studio until it's stopped."""
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="warning",
        timeout_graceful_shutdown=SHUTDOWN_TIMEOUT_SEC,
    )
    try:
        _Server(config).run()
    except KeyboardInterrupt:
        # uvicorn raises Ctrl+C again once it has shut down
        pass
