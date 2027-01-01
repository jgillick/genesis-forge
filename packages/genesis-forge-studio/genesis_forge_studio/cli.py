"""``gf-studio``: start the studio for a workspace, or open the one that's running."""

from __future__ import annotations

import argparse
import contextlib
import errno
import socket
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from .files import WorkspaceInUseError, WorkspaceLock
from .launcher import open_from_shortcut
from .running import (
    START_CHECK_SEC,
    RunningStudio,
    StudioNotAnswering,
    StudioNotStarted,
    StudioRegistry,
)
from .settings import Settings
from .shortcut import add_shortcut
from .window import open_studio

if TYPE_CHECKING:
    from .workspace import Workspace

DEFAULT_HOST = "127.0.0.1"
# The port to use when none is given, if it's free
DEFAULT_PORT = 8765
# The --host values that serve the studio on every address this computer has
ALL_ADDRESSES = ("0.0.0.0", "::")
# Windows retries for seconds before it says that nothing is listening
PORT_CHECK_SEC = 0.5


class WorkspaceUnavailable(Exception):
    """The studio can't use a folder as its workspace. The message says why, in a sentence."""


def main() -> None:
    parser = _argument_parser()
    args = parser.parse_args()
    if args.command == "mcp":
        from .mcp_bridge import run_bridge

        run_bridge(args.mcp_workspace or args.workspace)
        return
    if args.command == "shortcut":
        _add_shortcut(parser, opens=args.open)
        return

    registry = StudioRegistry(separate=args.separate)
    uses_running = not args.separate and _use_main_studio(parser, args, registry)
    if not uses_running:
        _run_studio(parser, args, registry)


def _use_main_studio(
    parser: argparse.ArgumentParser, args: argparse.Namespace, registry: StudioRegistry
) -> bool:
    """
    Open the main studio if there is one. Otherwise, this process's studio becomes the main one.

    Returns:
        Whether there was one to open.
    """
    is_opened = False
    while not is_opened:
        try:
            running = registry.become_main()
        except StudioNotAnswering as error:
            parser.exit(1, f"{error}. Stop it, then try again.\n")
        if running is None:
            return False
        # If the studio quits just then, look again
        is_opened = _use_running(parser, args, running)
    return True


def _run_studio(
    parser: argparse.ArgumentParser, args: argparse.Namespace, registry: StudioRegistry
) -> None:
    """Serve a new studio until it's stopped, and open its page."""
    port = _pick_port(parser, args.host, args.port)

    # Imported here because it takes several seconds, which --help, opening the running studio and
    # the MCP bridge shouldn't wait for
    from .server import LOOPBACK_HOSTS, create_app, serve

    settings = Settings()
    workspace = _first_workspace(parser, args.workspace, settings)
    served_everywhere = args.host in ALL_ADDRESSES
    allowed_hosts = [*LOOPBACK_HOSTS, args.host, *args.allow_host]
    if served_everywhere:
        allowed_hosts += _network_names()
    if args.host not in LOOPBACK_HOSTS:
        print(
            f"Warning: the studio is served on {args.host}, with no login. Anyone who "
            "can reach it can run code on this computer."
        )

    url = _studio_url(args.host, port)
    if workspace is None:
        workspace_note = "pick a workspace in the studio"
    else:
        workspace_note = f"workspace {workspace.root}"
    print(f"Genesis Forge Studio: {url}  ({workspace_note})")
    app = create_app(workspace, allowed_hosts, settings, served_everywhere)
    lifetime = app.state.studio.lifetime
    # There's no terminal to stop these from, so they quit even when the page is a browser tab
    lifetime.quits_by_itself = args.background or args.from_shortcut

    def open_page() -> None:
        in_app_window = open_studio(url, in_tab=args.browser)
        if in_app_window:
            lifetime.quits_by_itself = True

    def on_ready() -> None:
        registry.add(url)
        shows_page = not (args.no_browser or args.background)
        if shows_page:
            # Starting a browser can take a moment, which the server shouldn't wait for
            threading.Thread(target=open_page, daemon=True).start()

    try:
        serve(app, args.host, port, on_ready)
    finally:
        registry.remove()


def _first_workspace(
    parser: argparse.ArgumentParser, asked_for: Path | None, settings: Settings
) -> Workspace | None:
    """
    The workspace to start in: the one that was asked for, or the one opened last. None if the
    last one can't be opened now, and then the studio asks for one.
    """
    root = asked_for or settings.workspace
    if root is None:
        return None
    try:
        workspace = _open_workspace(root)
    except WorkspaceUnavailable as error:
        if asked_for is not None:
            parser.exit(1, f"{error} Pick another folder with -w.\n")
        print(error)
        return None
    settings.opened(workspace.root)
    return workspace


def _add_shortcut(parser: argparse.ArgumentParser, opens: bool) -> None:
    try:
        path = add_shortcut()
    except OSError as error:
        parser.exit(1, f"Couldn't add the studio to your apps: {error}\n")
    print(f"Added the studio to your apps: {path}")
    if opens:
        print("Opening it. The first time can take a minute…")
        try:
            open_from_shortcut()
        except StudioNotStarted as error:
            parser.exit(1, f"{error}\n")


def _use_running(
    parser: argparse.ArgumentParser, args: argparse.Namespace, running: RunningStudio
) -> bool:
    """
    Open the studio that's already running, in the workspace that was asked for.

    Returns:
        Whether it was still running.
    """
    shows_page = not (args.no_browser or args.background)
    if shows_page:
        try:
            running.expect_page(stays_open=args.browser)
        except httpx.HTTPError:
            time.sleep(START_CHECK_SEC)
            return False
    print(f"Genesis Forge Studio is already running: {running.url}")
    asks_for_address = args.port is not None or args.host != DEFAULT_HOST
    if asks_for_address or args.allow_host:
        print(
            "To serve it another way, quit it first. Or use --separate to run a second one."
        )
    if args.workspace is not None:
        _switch_workspace(parser, running, args.workspace)
    if shows_page:
        open_studio(running.url, in_tab=args.browser)
    return True


def _switch_workspace(
    parser: argparse.ArgumentParser, running: RunningStudio, root: Path
) -> None:
    """Have the running studio open another workspace, unless that would lose something."""
    is_folder = root.is_dir()
    if not is_folder:
        parser.error(f"{root} isn't a folder")
    root = root.resolve()
    is_open = running.workspace == str(root)
    if is_open:
        return
    if running.training:
        print(
            f"It's training in {running.workspace}, so it can't switch to {root} yet. Stop the "
            "run or wait for it to end, then switch in the studio."
        )
        return
    if running.unsaved_edits:
        print(
            f"It has unsaved edits in {running.workspace}. Save them, then switch to {root} "
            "in the studio."
        )
        return
    try:
        running.open_workspace(root)
    except httpx.HTTPStatusError as error:
        print(f"It couldn't open {root}: {error.response.json()['detail']}")
    except httpx.HTTPError as error:
        print(f"It couldn't open {root}: {error}")


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gf-studio",
        description="Build, train and watch your robot learn, all in one place.",
    )
    parser.add_argument(
        "-w", "--workspace", type=Path,
        help="The folder to find experiments in and keep studio state in. Defaults to the one "
        "opened last; the first time, the studio asks for one.",
    )  # fmt: skip
    parser.add_argument(
        "--host", default=DEFAULT_HOST,
        help="The address to serve on. The studio has no login and runs code, so anything "
        "other than this computer's own (127.0.0.1) lets anyone who can reach it do that.",
    )  # fmt: skip
    parser.add_argument(
        "--allow-host", action="append", default=[], metavar="NAME",
        help="Another name people reach this computer by, like studio.example.com. Only needed "
        "with --host. Can be given more than once.",
    )  # fmt: skip
    parser.add_argument(
        "-p", "--port", type=int,
        help=f"The port to serve on. Defaults to {DEFAULT_PORT}, or any free port if another "
        "app has that one.",
    )  # fmt: skip
    page = parser.add_mutually_exclusive_group()
    page.add_argument(
        "--browser", action="store_true",
        help="Open in a browser tab instead of a window of its own. Closing the tab leaves the "
        "studio running.",
    )  # fmt: skip
    page.add_argument(
        "--no-browser", action="store_true", help="Don't open a window or a tab."
    )
    # How gf-studio mcp starts the studio: with no page, and quitting once nothing uses it
    page.add_argument("--background", action="store_true", help=argparse.SUPPRESS)
    # How the app's icon starts it
    parser.add_argument("--from-shortcut", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--separate", action="store_true",
        help="Start another studio, even if one is running, like for a second GPU. Each needs "
        "its own workspace.",
    )  # fmt: skip

    commands = parser.add_subparsers(dest="command", metavar="")
    mcp = commands.add_parser(
        "mcp",
        help="Connect an AI assistant, like Claude Code, to the studio.",
        description="An MCP server for AI assistants, over stdin and stdout. It uses the "
        "studio that's running, and starts one when it's needed.",
    )
    mcp.add_argument(
        "-w", "--workspace", type=Path, dest="mcp_workspace",
        metavar="WORKSPACE",
        help="Use the studio that has this workspace open. Only needed with --separate studios.",
    )  # fmt: skip
    shortcut = commands.add_parser(
        "shortcut",
        help="Add the studio to your apps, to open it without a terminal.",
        description="Add the studio to your Applications folder, Start menu or app launcher.",
    )
    shortcut.add_argument("--open", action="store_true", help="Then open the studio.")
    return parser


def _network_names() -> list[str]:
    """The names other computers on a home network reach this one by."""
    hostname = socket.gethostname()
    # Besides the plain name, there's the same name with .local on the end
    return [hostname, f"{hostname.removesuffix('.local')}.local"]


def _studio_url(host: str, port: int) -> str:
    """The address to open the studio at on this computer."""
    if host in ALL_ADDRESSES:
        # These mean "every address" to a server, and aren't an address to open
        host = "localhost"
    elif ":" in host:
        # In a URL, an IPv6 address goes in brackets, to tell its colons from the port's
        host = f"[{host}]"
    return f"http://{host}:{port}"


def _pick_port(parser: argparse.ArgumentParser, host: str, port: int | None) -> int:
    """
    The port to serve on. Exits with advice if the port that was asked for is taken, since
    something else may count on it, like an SSH tunnel.
    """
    is_free = _is_port_free(host, port or DEFAULT_PORT)
    if is_free:
        return port or DEFAULT_PORT
    if port is None:
        with socket.create_server((host, 0), family=_address_family(host)) as probe:
            return probe.getsockname()[1]
    parser.exit(
        1,
        f"Port {port} is already in use by another app. Pick a different one, like "
        f"--port {port + 1}, or leave out --port to use any that's free.\n",
    )


def _is_port_free(host: str, port: int) -> bool:
    # A Mac lets one app take a port on every address, and another take it on one of them. Only
    # one of the two would get this computer's requests.
    opened_at = "localhost" if host in ALL_ADDRESSES else host
    with contextlib.suppress(OSError):
        socket.create_connection((opened_at, port), PORT_CHECK_SEC).close()
        return False
    try:
        socket.create_server((host, port), family=_address_family(host)).close()
    except OSError as error:
        # Windows refuses the ports it keeps for itself with "permission denied"
        is_reserved = sys.platform == "win32" and error.errno == errno.EACCES
        # The server reports any other problem with the address when it starts
        return error.errno != errno.EADDRINUSE and not is_reserved
    return True


def _address_family(host: str) -> socket.AddressFamily:
    return socket.AF_INET6 if ":" in host else socket.AF_INET


def _open_workspace(root: Path) -> Workspace:
    """
    Raises:
        WorkspaceUnavailable: If the studio can't use the folder.
    """
    from .workspace import Workspace

    is_folder = root.is_dir()
    if not is_folder:
        raise WorkspaceUnavailable(f"{root} isn't a folder.")
    # The studio takes the lock itself when it starts. Take it and let go here first, so a
    # problem is reported in one line instead of a traceback.
    try:
        workspace = Workspace.open(root)
        lock = WorkspaceLock(workspace.state_dir)
        lock.acquire()
    except WorkspaceInUseError as error:
        raise WorkspaceUnavailable(f"{error}.") from None
    except OSError as error:
        raise WorkspaceUnavailable(
            f"Couldn't write to {root}: {error.strerror}."
        ) from None
    lock.release()
    return workspace


if __name__ == "__main__":
    main()
