"""The studio's web server: the API, the MCP server, the TensorBoard proxy, and the frontend."""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import os
import signal
from collections.abc import Callable, Collection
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
from .routes import app as app_routes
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
    any_address: bool = False,
) -> FastAPI:
    """
    The studio's app.

    Args:
        workspace: Where its experiments are, or ``None`` to ask for a workspace in the browser.
        allowed_hosts: The names it answers to, without ports.
        settings: Where the workspaces opened are remembered. Defaults to the user's settings.
        any_address: Answer to any IP address too, for a studio served on all of this computer's.
            A page elsewhere can point its own name at this computer, but not an address.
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
        """Start the studio's background work with the server, and stop it at the end."""
        studio.start()
        watching = asyncio.create_task(studio.lifetime.watch())
        async with mcp.session_manager.run():
            yield
        watching.cancel()
        await studio.shutdown()

    app = FastAPI(title="Genesis Forge Studio", lifespan=lifespan)
    app.state.studio = studio
    _refuse_other_sites(app, allowed_hosts, any_address)
    _add_api(app, studio)
    # The tools for AI assistants, like Claude Code. See mcp_server.py.
    app.router.routes.extend(mcp_app.routes)
    _add_tensorboard(app, studio)
    # Last, since the frontend's route answers every path that no route above takes
    _add_frontend(app)
    return app


def _refuse_other_sites(
    app: FastAPI, allowed_hosts: Collection[str], any_address: bool
) -> None:
    """Check where every request comes from. See :func:`create_app` for the arguments."""
    # Browsers send host names in lower case
    allowed_names = {name.lower() for name in allowed_hosts}

    @app.middleware("http")
    async def same_site_only(request: Request, call_next):
        """
        Refuse requests from other sites, since the API runs code.

        A page on another site can reach a local port in two ways. It can send requests to the
        port, which then carry the page's own origin. Or it can point its own name at 127.0.0.1,
        and then the requests carry that name as their host. So both are checked.
        """
        host = urlsplit(f"//{request.headers.get('host', '')}").hostname
        is_allowed = host in allowed_names or (any_address and _is_ip_address(host))
        if not is_allowed:
            return PlainTextResponse(f"The studio doesn't answer to {host}", 400)
        # Browsers send the page's origin with every request it makes to another site
        origin = request.headers.get("origin")
        if origin is not None:
            origin_host = urlsplit(origin).hostname
            if origin_host not in (*LOOPBACK_HOSTS, host):
                return PlainTextResponse(f"Requests from {origin} aren't allowed", 403)
        # A request for an image or a script has no origin, but the browser still marks it as
        # coming from another site
        from_elsewhere = request.headers.get("sec-fetch-site") == "cross-site"
        is_page = not request.url.path.startswith(("/api", "/mcp", PATH_PREFIX))
        if from_elsewhere and not is_page:
            return PlainTextResponse("Requests from other sites aren't allowed", 403)
        response = await call_next(request)
        # Another site could show the studio in a frame, and trick someone into clicking in it.
        # The studio shows TensorBoard in a frame of its own.
        response.headers.append("Content-Security-Policy", "frame-ancestors 'self'")
        return response


def _add_api(app: FastAPI, studio: Studio) -> None:
    """Add the routes that the frontend calls."""

    def same_workspace(request: Request) -> None:
        """Refuse a request from a page that still shows another workspace."""
        shown_workspace = request.headers.get(WORKSPACE_HEADER)
        if shown_workspace is not None:
            # The page percent-encodes the path, since a header can only hold plain ASCII
            shown_workspace = unquote(shown_workspace)
        studio.check_workspace(shown_workspace)

    app.include_router(app_routes.router)
    app.include_router(workspaces.router)
    for module in (runs, specs, robot, code):
        app.include_router(module.router, dependencies=[Depends(same_workspace)])

    @app.exception_handler(PreviewError)
    async def preview_failed(request: Request, error: PreviewError):
        # Genesis couldn't build what was asked for. The cause is most likely in the spec, so
        # this is reported as a problem with the request.
        return JSONResponse({"detail": str(error)}, status_code=422)


def _add_tensorboard(app: FastAPI, studio: Studio) -> None:
    """Pass every request under ``/tensorboard/`` on to TensorBoard."""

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


def _add_frontend(app: FastAPI) -> None:
    """Serve the built frontend, or a page that says how to build it."""
    is_frontend_built = (STATIC_DIR / "index.html").exists()
    if is_frontend_built:
        app.mount(
            "/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="assets"
        )

        @app.get("/{path:path}", include_in_schema=False)
        def frontend(path: str):
            # The path can be another computer's, like //evil/share, and any website can ask for
            # it. Just looking for that file would have Windows sign in to the other computer.
            file = Path(os.path.normpath(STATIC_DIR / path))
            is_static_file = file.is_relative_to(STATIC_DIR) and file.is_file()
            if is_static_file:
                return FileResponse(file)
            # Any other path is a page, which the frontend shows by reading the URL
            # The studio's window keeps its cache when it's closed. A saved page would show the
            # old frontend after an update.
            return FileResponse(
                STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"}
            )

    else:

        @app.get("/", include_in_schema=False)
        def frontend_missing():
            return HTMLResponse(
                "<h1>Genesis Forge Studio</h1><p>The frontend isn't built. Run "
                "<code>just studio-build</code>, or <code>just studio-dev</code> to develop it.</p>",
                status_code=503,
            )


def _is_ip_address(host: str | None) -> bool:
    try:
        ipaddress.ip_address(host or "")
    except ValueError:
        return False
    return True


class _Server(uvicorn.Server):
    """
    A web server that tells the studio when it's stopping.

    Args:
        config: uvicorn's settings, with the studio's app.
        on_ready: Called once the server answers requests.
    """

    def __init__(self, config: uvicorn.Config, on_ready: Callable[[], None]):
        super().__init__(config)
        self._on_ready = on_ready
        self._studio: Studio = config.app.state.studio
        self._studio.lifetime.on_quit = self.stop

    async def startup(self, sockets: list | None = None) -> None:
        await super().startup(sockets)
        self._on_ready()

    def stop(self) -> None:
        """Stop serving, once the requests being answered are done."""
        self._say_stopping()
        self.should_exit = True

    # uvicorn names the parameter sig, so it keeps that name here
    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        self._say_stopping()
        super().handle_exit(sig, frame)

    def _say_stopping(self) -> None:
        if not self.should_exit:
            # There's nowhere to print to when the terminal has been closed
            with contextlib.suppress(OSError):
                print("Stopping the studio, and its run if one is training…")
        self._studio.closing = True


def serve(app: FastAPI, host: str, port: int, on_ready: Callable[[], None]) -> None:
    """
    Serve the studio until it's stopped.

    Args:
        app: The studio's app, from :func:`create_app`.
        host: The address to serve on.
        port: The port to serve on.
        on_ready: Called once the studio answers requests.
    """
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="warning",
        timeout_graceful_shutdown=SHUTDOWN_TIMEOUT_SEC,
    )
    server = _Server(config, on_ready)
    # Closing the terminal hangs up on the studio, which would end it without stopping its run.
    # Leave it alone when it's ignored, which is how nohup keeps a program going.
    # Windows has no such signal, and ends the studio's run along with it.
    hangup = getattr(signal, "SIGHUP", None)
    if hangup is not None:
        is_default = signal.getsignal(hangup) is signal.SIG_DFL
        if is_default:
            signal.signal(hangup, server.handle_exit)
    try:
        server.run()
    except KeyboardInterrupt:
        # uvicorn raises Ctrl+C again after shutting down. The studio has already stopped.
        pass
